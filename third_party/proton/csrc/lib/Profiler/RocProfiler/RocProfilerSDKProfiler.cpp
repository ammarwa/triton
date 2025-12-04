#include "Profiler/RocProfiler/RocProfilerSDKProfiler.h"
#include "Context/Context.h"
#include "Data/Metric.h"
#include "Driver/GPU/HipApi.h"
#include "Driver/GPU/HsaApi.h"
#include "Driver/GPU/RocProfilerApi.h"
#include "Runtime/HipRuntime.h"
#include "Utility/Env.h"

// Include HSA headers before rocprofiler-sdk to avoid conflicts
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <chrono>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>

#include <cxxabi.h>
#include <unistd.h>
#include <dlfcn.h>
#include <cstring>

namespace proton {

// Static constructor to set ROCP_TOOL_LIBRARIES before HIP/HSA are loaded
// This ensures rocprofiler-sdk can intercept the API dispatch tables
__attribute__((constructor(101))) // Priority 101 to run very early
static void initRocProfilerToolLibrary() {
  // Get the path to the current library (libproton.so)
  Dl_info dl_info;
  if (dladdr((void*)initRocProfilerToolLibrary, &dl_info) && dl_info.dli_fname) {
    const char* existing = std::getenv("ROCP_TOOL_LIBRARIES");
    if (existing == nullptr || std::strlen(existing) == 0) {
      // Set ROCP_TOOL_LIBRARIES to point to libproton.so
      setenv("ROCP_TOOL_LIBRARIES", dl_info.dli_fname, 0);
      std::cerr << "[PROTON] Set ROCP_TOOL_LIBRARIES=" << dl_info.dli_fname << std::endl;
    } else {
      // Check if our library is already in the list
      if (std::strstr(existing, dl_info.dli_fname) == nullptr) {
        // Append to existing value
        std::string new_value = std::string(existing) + ":" + dl_info.dli_fname;
        setenv("ROCP_TOOL_LIBRARIES", new_value.c_str(), 1);
        std::cerr << "[PROTON] Updated ROCP_TOOL_LIBRARIES=" << new_value << std::endl;
      }
    }
  }
}

template <>
thread_local GPUProfiler<RocProfilerSDKProfiler>::ThreadState
    GPUProfiler<RocProfilerSDKProfiler>::threadState(
        RocProfilerSDKProfiler::instance());

template <>
thread_local std::deque<size_t>
    GPUProfiler<RocProfilerSDKProfiler>::Correlation::externIdQueue{};

namespace {

// Device info mapping for rocprofiler-sdk
class DeviceInfo : public Singleton<DeviceInfo> {
public:
  DeviceInfo() = default;

  int mapAgentIdToDeviceId(rocprofiler_agent_id_t agent_id) {
    // Simple mapping: use the agent handle's lower bits as device ID
    // This works for most cases where agent IDs are sequential
    // A more robust implementation would query HSA for device topology
    return static_cast<int>(agent_id.handle % 16);
  }
};

// Convert kernel dispatch record to metric
std::shared_ptr<Metric>
convertKernelDispatchToMetric(
    const rocprofiler_buffer_tracing_kernel_dispatch_record_t *record) {
  if (record->start_timestamp >= record->end_timestamp) {
    return nullptr;
  }

  auto deviceId = DeviceInfo::instance().mapAgentIdToDeviceId(
      record->dispatch_info.agent_id);

  return std::make_shared<KernelMetric>(
      static_cast<uint64_t>(record->start_timestamp),
      static_cast<uint64_t>(record->end_timestamp), 1,
      static_cast<uint64_t>(deviceId), static_cast<uint64_t>(DeviceType::HIP),
      static_cast<uint64_t>(record->dispatch_info.queue_id.handle));
}

// Get HIP API name from operation ID
std::string getHipApiName(uint32_t operation_id) {
  const char *name = nullptr;
  uint64_t name_len = 0;

  auto status = rocprofiler::queryBufferTracingKindOperationName<false>(
      ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API,
      operation_id,
      &name,
      &name_len);

  if (status == ROCPROFILER_STATUS_SUCCESS && name != nullptr) {
    return std::string(name);
  }

  return "hip_api_" + std::to_string(operation_id);
}

// Convert HIP API record to metric
std::shared_ptr<Metric>
convertHipApiToMetric(
    const rocprofiler_buffer_tracing_hip_api_record_t *record,
    const std::string &apiName) {
  if (record->start_timestamp >= record->end_timestamp) {
    return nullptr;
  }

  // HIP API calls are on the host, use FlexibleMetric with duration
  uint64_t duration = record->end_timestamp - record->start_timestamp;
  return std::make_shared<FlexibleMetric>("time (ns)", duration);
}

// Process HIP API record
void processHipApi(
    RocProfilerSDKProfiler::CorrIdToExternIdMap &corrIdToExternId,
    std::set<Data *> &dataSet,
    const rocprofiler_buffer_tracing_hip_api_record_t *record) {

  auto correlationId = record->correlation_id.internal;

  if (!corrIdToExternId.contain(correlationId))
    return;

  auto [parentId, numInstances] = corrIdToExternId.at(correlationId);

  if (parentId == Scope::DummyScopeId)
    return;

  std::string apiName = getHipApiName(record->operation);

  auto metric = convertHipApiToMetric(record, apiName);
  if (!metric)
    return;

  for (auto *data : dataSet) {
    auto scopeId = data->addOp(parentId, apiName);
    data->addMetric(scopeId, metric);
  }

  --numInstances;
  if (numInstances == 0) {
    corrIdToExternId.erase(correlationId);
  } else {
    corrIdToExternId[correlationId].second = numInstances;
  }
}

// Process kernel dispatch record
void processKernelDispatch(
    RocProfilerSDKProfiler::CorrIdToExternIdMap &corrIdToExternId,
    size_t externId, std::set<Data *> &dataSet,
    const rocprofiler_buffer_tracing_kernel_dispatch_record_t *record,
    bool isAPI, bool isGraph, const std::string &kernelName) {

  if (externId == Scope::DummyScopeId)
    return;

  auto correlationId = record->correlation_id.internal;

  if (!corrIdToExternId.contain(correlationId))
    return;

  auto [parentId, numInstances] = corrIdToExternId.at(correlationId);

  auto metric = convertKernelDispatchToMetric(record);
  if (!metric)
    return;

  if (!isGraph) {
    for (auto *data : dataSet) {
      auto scopeId = parentId;
      if (isAPI) {
        scopeId = data->addOp(parentId, kernelName);
      }
      data->addMetric(scopeId, metric);
    }
  } else {
    // Graph kernels
    for (auto *data : dataSet) {
      auto externId = data->addOp(parentId, kernelName);
      data->addMetric(externId, metric);
    }
  }

  --numInstances;
  if (numInstances == 0) {
    corrIdToExternId.erase(correlationId);
  } else {
    corrIdToExternId[correlationId].second = numInstances;
  }
}

} // namespace

// Kernel symbol mapping for rocprofiler-sdk
struct KernelInfo {
  std::unordered_map<rocprofiler_kernel_id_t, std::string> kernelNames;
  std::mutex mutex;

  void addKernel(rocprofiler_kernel_id_t kernel_id,
                 const char *kernel_name) {
    std::lock_guard<std::mutex> lock(mutex);
    if (kernel_name != nullptr) {
      kernelNames[kernel_id] = std::string(kernel_name);
    }
  }

  std::string getKernelName(rocprofiler_kernel_id_t kernel_id) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = kernelNames.find(kernel_id);
    if (it != kernelNames.end()) {
      return it->second;
    }
    return "unknown_kernel";
  }
};

static KernelInfo globalKernelInfo;

// Global state for rocprofiler-sdk registration
struct RocProfilerState {
  static rocprofiler_context_id_t globalContext;
  static rocprofiler_buffer_id_t globalBuffer;
  static bool initialized;
  static std::mutex initMutex;
};

rocprofiler_context_id_t RocProfilerState::globalContext = {0};
rocprofiler_buffer_id_t RocProfilerState::globalBuffer = {0};
bool RocProfilerState::initialized = false;
std::mutex RocProfilerState::initMutex;

// Forward declare callbacks that will be used during registration
static void bufferTracingCallback(rocprofiler_context_id_t context,
                                   rocprofiler_buffer_id_t buffer_id,
                                   rocprofiler_record_header_t **headers,
                                   size_t num_headers, void *user_data,
                                   uint64_t drop_count);

static void codeObjectCallback(rocprofiler_callback_tracing_record_t record,
                                rocprofiler_user_data_t *user_data,
                                void *callback_data);

static void hipApiCallback(rocprofiler_callback_tracing_record_t record,
                           rocprofiler_user_data_t *user_data,
                           void *callback_data);

struct RocProfilerSDKProfiler::RocProfilerSDKProfilerPimpl
    : public GPUProfiler<RocProfilerSDKProfiler>::GPUProfilerPimplInterface {

  RocProfilerSDKProfilerPimpl(RocProfilerSDKProfiler &profiler)
      : GPUProfiler<RocProfilerSDKProfiler>::GPUProfilerPimplInterface(
            profiler) {
    runtime = &HipRuntime::instance();
    metricBuffer = std::make_unique<MetricBuffer>(1024 * 1024 * 64, runtime);

    // Context will be created during rocprofiler initialization
    clientContext = rocprofiler_context_id_t{0};
    clientBuffer = rocprofiler_buffer_id_t{0};
  }

  virtual ~RocProfilerSDKProfilerPimpl() = default;

  void doStart() override;
  void doFlush() override;
  void doStop() override;

  rocprofiler_context_id_t clientContext;
  rocprofiler_buffer_id_t clientBuffer;

  static constexpr size_t BufferSize = 64 * 1024 * 1024;
  static constexpr size_t BufferWatermark = BufferSize - (BufferSize / 8);

  ThreadSafeMap<uint64_t, bool, std::unordered_map<uint64_t, bool>>
      CorrIdToIsHipGraph;

  ThreadSafeMap<hipGraphExec_t, hipGraph_t,
                std::unordered_map<hipGraphExec_t, hipGraph_t>>
      GraphExecToGraph;

  ThreadSafeMap<hipGraph_t, uint32_t, std::unordered_map<hipGraph_t, uint32_t>>
      GraphToNumInstances;

  ThreadSafeMap<hipStream_t, uint32_t,
                std::unordered_map<hipStream_t, uint32_t>>
      StreamToCaptureCount;

  ThreadSafeMap<hipStream_t, bool, std::unordered_map<hipStream_t, bool>>
      StreamToCapture;
};

// Code object callback - free function in proton namespace
static void codeObjectCallback(rocprofiler_callback_tracing_record_t record,
                                rocprofiler_user_data_t *user_data,
                                void *callback_data) {
  if (record.kind == ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT &&
      record.operation == ROCPROFILER_CODE_OBJECT_LOAD) {
    if (record.phase == ROCPROFILER_CALLBACK_PHASE_UNLOAD) {
      // Flush buffer on code object unload
      auto flush_status = rocprofiler::flushBuffer<false>(RocProfilerState::globalBuffer);
      (void)flush_status; // Ignore busy status
    }
  } else if (record.kind == ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT &&
             record.operation ==
                 ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER) {
    auto *data = static_cast<
        rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t *>(
        record.payload);
    if (record.phase == ROCPROFILER_CALLBACK_PHASE_LOAD) {
      globalKernelInfo.addKernel(data->kernel_id, data->kernel_name);
    }
  }
}

// HIP API callback - free function in proton namespace
static void hipApiCallback(rocprofiler_callback_tracing_record_t record,
                           rocprofiler_user_data_t *user_data,
                           void *callback_data) {
  auto &profiler =
      dynamic_cast<RocProfilerSDKProfiler &>(RocProfilerSDKProfiler::instance());
  auto *pImpl = dynamic_cast<RocProfilerSDKProfiler::RocProfilerSDKProfilerPimpl *>(
      profiler.pImpl.get());

  if (record.kind != ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API)
    return;

  auto *data =
      static_cast<rocprofiler_callback_tracing_hip_api_data_t *>(record.payload);

  // Track kernel launches for graph capture
  // This is a simplified version - full implementation would need to handle
  // all the HIP API calls similar to the roctracer version

  (void)pImpl; // Suppress unused warning for now
  (void)data;
}

// Buffer tracing callback - free function in proton namespace
static void bufferTracingCallback(rocprofiler_context_id_t context,
                                   rocprofiler_buffer_id_t buffer_id,
                                   rocprofiler_record_header_t **headers,
                                   size_t num_headers, void *user_data,
                                   uint64_t drop_count) {
  auto &profiler =
      dynamic_cast<RocProfilerSDKProfiler &>(RocProfilerSDKProfiler::instance());
  auto *pImpl = dynamic_cast<RocProfilerSDKProfiler::RocProfilerSDKProfilerPimpl *>(
      profiler.pImpl.get());
  auto dataSet = profiler.getDataSet();
  auto &correlation = profiler.correlation;

  if (drop_count > 0) {
    std::cerr << "[PROTON] rocprofiler-sdk dropped " << drop_count
              << " records" << std::endl;
  }

  uint64_t maxCorrelationId = 0;

  for (size_t i = 0; i < num_headers; ++i) {
    auto *header = headers[i];

    if (header->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
        header->kind == ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API) {

      auto *record = static_cast<rocprofiler_buffer_tracing_hip_api_record_t *>(
          header->payload);

      maxCorrelationId = std::max<uint64_t>(maxCorrelationId,
                                            record->correlation_id.internal);

      // Debug: Check if we're receiving HIP API records
      static int hip_api_count = 0;
      if (hip_api_count++ < 5) {
        std::cerr << "[PROTON] HIP API record: operation=" << record->operation
                  << " corr_id=" << record->correlation_id.internal
                  << " has_corr=" << correlation.corrIdToExternId.contain(record->correlation_id.internal)
                  << std::endl;
      }

      // Process HIP API call and add to profiling tree
      processHipApi(correlation.corrIdToExternId, dataSet, record);

    } else if (header->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
               header->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) {

      auto *record =
          static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t *>(
              header->payload);

      maxCorrelationId = std::max<uint64_t>(maxCorrelationId,
                                            record->correlation_id.internal);

      bool hasCorrelation =
          correlation.corrIdToExternId.contain(record->correlation_id.internal);

      if (!hasCorrelation)
        continue;

      auto externId = correlation.corrIdToExternId.at(
                                      record->correlation_id.internal).first;
      auto isAPI = correlation.apiExternIds.contain(externId);
      bool isGraph =
          pImpl->CorrIdToIsHipGraph.contain(record->correlation_id.internal);

      std::string kernelName =
          globalKernelInfo.getKernelName(record->dispatch_info.kernel_id);

      processKernelDispatch(correlation.corrIdToExternId,
                            externId, dataSet, record, isAPI, isGraph,
                            kernelName);
    }
  }

  correlation.complete(maxCorrelationId);
}

// Tool initialization callback - called by rocprofiler during registration
static int toolInitCallback(rocprofiler_client_finalize_t fini_func,
                            void *tool_data) {
  std::lock_guard<std::mutex> lock(RocProfilerState::initMutex);

  if (RocProfilerState::initialized) {
    return 0; // Already initialized
  }

  // Create context using dispatch layer
  auto status = rocprofiler::createContext<false>(&RocProfilerState::globalContext);
  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to create rocprofiler context: " << status << std::endl;
    return -1;
  }

  // Configure code object tracing for kernel symbol registration
  rocprofiler_tracing_operation_t code_object_ops[] = {
      ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER};

  status = rocprofiler::configureCallbackTracingService<false>(
      RocProfilerState::globalContext,
      ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT,
      code_object_ops, 1,
      codeObjectCallback,
      nullptr);

  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to configure code object tracing: " << status << std::endl;
    return -1;
  }

  // Create buffer using dispatch layer
  constexpr size_t BufferSize = 64 * 1024 * 1024;
  constexpr size_t BufferWatermark = BufferSize - (BufferSize / 8);

  status = rocprofiler::createBuffer<false>(
      RocProfilerState::globalContext, BufferSize, BufferWatermark,
      ROCPROFILER_BUFFER_POLICY_LOSSLESS,
      bufferTracingCallback,
      nullptr, &RocProfilerState::globalBuffer);

  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to create buffer: " << status << std::endl;
    return -1;
  }

  // Configure HIP runtime API tracing using dispatch layer
  status = rocprofiler::configureBufferTracingService<false>(
      RocProfilerState::globalContext,
      ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API,
      nullptr, 0, RocProfilerState::globalBuffer);

  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to configure HIP API tracing: " << status << std::endl;
    return -1;
  }

  // Configure kernel dispatch tracing using dispatch layer
  status = rocprofiler::configureBufferTracingService<false>(
      RocProfilerState::globalContext,
      ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH,
      nullptr, 0, RocProfilerState::globalBuffer);

  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to configure kernel dispatch tracing: " << status << std::endl;
    return -1;
  }

  RocProfilerState::initialized = true;
  return 0;
}

// Tool finalization callback
static void toolFiniCallback(void *tool_data) {
  // Cleanup if needed
}

} // namespace proton

// Define rocprofiler_configure function - rocprofiler-sdk will call this during initialization
extern "C" {
rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t version,
                      const char* runtime_version,
                      uint32_t priority,
                      rocprofiler_client_id_t* client_id) {
  // Only activate if we're the main tool (priority 0)
  if (priority > 0) return nullptr;

  // Set client name for debugging
  client_id->name = "Proton";

  // Create configuration with init and fini callbacks
  static auto cfg = rocprofiler_tool_configure_result_t{
    sizeof(rocprofiler_tool_configure_result_t),
    proton::toolInitCallback,
    proton::toolFiniCallback,
    nullptr  // tool_data
  };

  return &cfg;
}
} // extern "C"

namespace proton {

void RocProfilerSDKProfiler::RocProfilerSDKProfilerPimpl::doStart() {
  // Check if initialization is needed (without holding lock)
  bool needsInit = false;
  {
    std::lock_guard<std::mutex> lock(RocProfilerState::initMutex);
    needsInit = !RocProfilerState::initialized;
  }

  // Force registration on first use (lazy initialization)
  // This ensures HIP/HSA are already loaded before rocprofiler initializes
  // IMPORTANT: Don't hold the mutex here because forceConfiguration calls back
  // into toolInitCallback which also needs the mutex
  if (needsInit) {
    auto status = rocprofiler::forceConfiguration<false>(rocprofiler_configure);
    if (status != ROCPROFILER_STATUS_SUCCESS) {
      std::cerr << "[PROTON] Failed to force rocprofiler configuration: " << status << std::endl;
      return;
    }
    // Wait a moment for initialization to complete
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  // Now check if initialization succeeded and get the context
  {
    std::lock_guard<std::mutex> lock(RocProfilerState::initMutex);
    if (!RocProfilerState::initialized) {
      std::cerr << "[PROTON] RocProfiler not initialized after force configure" << std::endl;
      return;
    }

    // Use the globally created context
    clientContext = RocProfilerState::globalContext;
    clientBuffer = RocProfilerState::globalBuffer;
  }

  // Start the context (this can be called anytime after creation)
  auto status = rocprofiler::startContext<false>(clientContext);
  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to start rocprofiler context: " << status << std::endl;
  }
}

void RocProfilerSDKProfiler::RocProfilerSDKProfilerPimpl::doFlush() {
  // Synchronize device
  std::ignore = hip::deviceSynchronize<true>();

  // Flush buffer
  profiler.correlation.flush(
      /*maxRetries=*/100, /*sleepMs=*/10, /*flush=*/
      [this]() {
        rocprofiler::flushBuffer<false>(this->clientBuffer);
      });
}

void RocProfilerSDKProfiler::RocProfilerSDKProfilerPimpl::doStop() {
  // Stop context
  if (clientContext.handle != 0) {
    auto status = rocprofiler::stopContext<false>(clientContext);
    if (status != ROCPROFILER_STATUS_SUCCESS) {
      std::cerr << "[PROTON] Failed to stop rocprofiler context: " << status << std::endl;
    }
  }
}

RocProfilerSDKProfiler::RocProfilerSDKProfiler() {
  pImpl = std::make_unique<RocProfilerSDKProfilerPimpl>(*this);
}

RocProfilerSDKProfiler::~RocProfilerSDKProfiler() = default;

void RocProfilerSDKProfiler::doSetMode(
    const std::vector<std::string> &modeAndOptions) {
  auto mode = modeAndOptions[0];
  if (!mode.empty()) {
    throw std::invalid_argument(
        "[PROTON] RocProfilerSDKProfiler: unsupported mode: " + mode);
  }
}

} // namespace proton
