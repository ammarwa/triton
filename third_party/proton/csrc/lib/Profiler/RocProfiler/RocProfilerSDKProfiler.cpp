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

// Store HIP API information for correlation with kernel dispatches
struct HipApiInfo {
  std::string apiName;
  uint64_t startTime;
  uint64_t endTime;
};

static std::unordered_map<uint64_t, HipApiInfo> hipApiCorrelationMap;
static std::mutex hipApiCorrelationMutex;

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
// Convert HIP API record to a FlexibleMetric containing timing information
std::shared_ptr<Metric>
convertHipApiToMetric(
    const rocprofiler_buffer_tracing_hip_api_record_t *record,
    const std::string &apiName) {
  // Validate timestamps
  if (record->start_timestamp >= record->end_timestamp) {
    return nullptr;
  }

  // Calculate duration in nanoseconds
  uint64_t duration = record->end_timestamp - record->start_timestamp;
  return std::make_shared<FlexibleMetric>("time (ns)", duration);
}

// Process HIP API record and add it to the profiling tree
// If the API call is correlated with a tracked scope, add it as a child operation
// Otherwise, store it for potential correlation with kernel dispatches
void processHipApi(
    RocProfilerSDKProfiler::CorrIdToExternIdMap &corrIdToExternId,
    std::set<Data *> &dataSet,
    const rocprofiler_buffer_tracing_hip_api_record_t *record) {

  auto correlationId = record->correlation_id.internal;
  std::string apiName = getHipApiName(record->operation);

  auto metric = convertHipApiToMetric(record, apiName);
  if (!metric)
    return;

  // Check if we have a correlation for this API call
  if (corrIdToExternId.contain(correlationId)) {
    // Correlated API call - add under the tracked scope
    auto [parentId, numInstances] = corrIdToExternId.at(correlationId);

    if (parentId != Scope::DummyScopeId) {
      // Calculate duration and add metrics using map-based approach for proper serialization
      uint64_t duration = record->end_timestamp - record->start_timestamp;

      for (auto *data : dataSet) {
        auto scopeId = data->addOp(parentId, apiName);
        data->addMetrics(scopeId, {{"time (ns)", duration}});
      }

      // Decrement instance count and clean up if no more instances expected
      --numInstances;
      if (numInstances == 0) {
        corrIdToExternId.erase(correlationId);
      } else {
        corrIdToExternId[correlationId].second = numInstances;
      }
    }
  } else {
    // Uncorrelated API call - store for potential kernel dispatch correlation
    // This allows kernel dispatches to find their parent HIP API call
    std::lock_guard<std::mutex> lock(hipApiCorrelationMutex);
    hipApiCorrelationMap[correlationId] = {
      apiName,
      record->start_timestamp,
      record->end_timestamp
    };
  }
}

// Process kernel dispatch record and add it to the profiling tree
// Handles both correlated and uncorrelated kernel dispatches
// Creates hierarchy: Scope -> [HIP API] -> Kernel when HIP API correlation exists
void processKernelDispatch(
    RocProfilerSDKProfiler::CorrIdToExternIdMap &corrIdToExternId,
    size_t externId, std::set<Data *> &dataSet,
    const rocprofiler_buffer_tracing_kernel_dispatch_record_t *record,
    bool isAPI, bool isGraph, const std::string &kernelName) {

  if (externId == Scope::DummyScopeId)
    return;

  auto correlationId = record->correlation_id.internal;

  // First check if this kernel dispatch is correlated with a HIP API call
  HipApiInfo hipApiInfo;
  bool hasHipApiCorrelation = false;
  {
    std::lock_guard<std::mutex> lock(hipApiCorrelationMutex);
    auto it = hipApiCorrelationMap.find(correlationId);
    if (it != hipApiCorrelationMap.end()) {
      hipApiInfo = it->second;
      hasHipApiCorrelation = true;
      // Remove from map after use to avoid memory growth
      hipApiCorrelationMap.erase(it);
    }
  }

  if (!corrIdToExternId.contain(correlationId))
    return;

  auto [parentId, numInstances] = corrIdToExternId.at(correlationId);

  auto metric = convertKernelDispatchToMetric(record);
  if (!metric)
    return;

  // If we have a correlated HIP API call, create the hierarchy: HIP API -> Kernel
  if (hasHipApiCorrelation) {
    // Calculate HIP API timing duration
    uint64_t hipApiDuration = hipApiInfo.endTime - hipApiInfo.startTime;

    if (!isGraph) {
      for (auto *data : dataSet) {
        // Add HIP API node as parent
        auto hipApiScopeId = data->addOp(parentId, hipApiInfo.apiName);
        data->addMetrics(hipApiScopeId, {{"time (ns)", hipApiDuration}});

        // Add kernel as child of HIP API
        if (isAPI) {
          auto kernelScopeId = data->addOp(hipApiScopeId, kernelName);
          data->addMetric(kernelScopeId, metric);
        } else {
          data->addMetric(hipApiScopeId, metric);
        }
      }
    } else {
      // Graph kernels
      for (auto *data : dataSet) {
        auto hipApiScopeId = data->addOp(parentId, hipApiInfo.apiName);
        data->addMetrics(hipApiScopeId, {{"time (ns)", hipApiDuration}});

        auto kernelScopeId = data->addOp(hipApiScopeId, kernelName);
        data->addMetric(kernelScopeId, metric);
      }
    }
  } else {
    // No HIP API correlation - use existing logic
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

// HIP API callback - called synchronously when HIP APIs are invoked
// Maps the API call's correlation ID to the current scope for later trace reconstruction
static void hipApiCallback(rocprofiler_callback_tracing_record_t record,
                           rocprofiler_user_data_t *user_data,
                           void *callback_data) {
  // Only process HIP Runtime API tracing
  if (record.kind != ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API) {
    return;
  }

  auto &profiler = dynamic_cast<RocProfilerSDKProfiler &>(RocProfilerSDKProfiler::instance());

  // Only process ENTER phase to correlate the API call with the current scope
  if (record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER) {
    // Extract the correlation ID from the record
    uint64_t correlation_id = record.correlation_id.internal;

    // Map this correlation ID to the current external ID (current scope on stack)
    // numInstances is 1 for regular API calls (could be more for graphs)
    size_t numInstances = 1;
    profiler.correlation.correlate(correlation_id, numInstances);
  }
}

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

// External correlation ID request callback (NOT CURRENTLY USED)
// This implementation uses push/pop APIs instead of callback-based correlation
// Kept for potential future use
static int externalCorrelationIdRequestCallback(
    rocprofiler_thread_id_t thread_id,
    rocprofiler_context_id_t context,
    rocprofiler_external_correlation_id_request_kind_t kind,
    rocprofiler_tracing_operation_t operation,
    uint64_t internal_correlation_id,
    rocprofiler_user_data_t* external_correlation_id,
    void* user_data) {

  (void)thread_id;
  (void)context;
  (void)kind;
  (void)operation;
  (void)internal_correlation_id;
  (void)user_data;

  auto &profiler = dynamic_cast<RocProfilerSDKProfiler &>(RocProfilerSDKProfiler::instance());

  // Get the current externId from Proton's correlation stack
  if (profiler.correlation.externIdQueue.size() > 0) {
    size_t externId = profiler.correlation.externIdQueue.back();
    external_correlation_id->value = externId;
    return 0; // Success
  }

  // No externId available
  external_correlation_id->value = 0;
  return 1; // Indicate we didn't provide an external ID
}

// Buffer tracing callback - asynchronously processes completed GPU events
// Handles both HIP API records and kernel dispatch records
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

  // Warn if rocprofiler dropped records due to buffer overflow
  if (drop_count > 0) {
    std::cerr << "[PROTON] WARNING: rocprofiler-sdk dropped " << drop_count
              << " records due to buffer overflow" << std::endl;
  }

  // Process all records in the buffer
  for (size_t i = 0; i < num_headers; ++i) {
    auto *header = headers[i];

    if (header->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
        header->kind == ROCPROFILER_BUFFER_TRACING_HIP_RUNTIME_API) {

      auto *record = static_cast<rocprofiler_buffer_tracing_hip_api_record_t *>(
          header->payload);

      // Process HIP API call and add to profiling tree
      processHipApi(correlation.corrIdToExternId, dataSet, record);

    } else if (header->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
               header->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) {

      auto *record =
          static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t *>(
              header->payload);

      // Try to get externId from rocprofiler's external correlation ID first
      size_t externId = 0;
      if (record->correlation_id.external.value != 0) {
        // rocprofiler provided an external correlation ID - use it directly
        externId = record->correlation_id.external.value;
      } else {
        // Fall back to checking corrIdToExternId map (for internal correlation)
        bool hasCorrelation =
            correlation.corrIdToExternId.contain(record->correlation_id.internal);

        if (!hasCorrelation)
          continue;

        externId = correlation.corrIdToExternId.at(
                                        record->correlation_id.internal).first;
      }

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
}

// Tool initialization callback - called by rocprofiler during registration
static int toolInitCallback(rocprofiler_client_finalize_t fini_func,
                            void *tool_data) {
  std::cerr << "[PROTON] toolInitCallback() called" << std::endl;
  std::lock_guard<std::mutex> lock(RocProfilerState::initMutex);

  if (RocProfilerState::initialized) {
    std::cerr << "[PROTON] Already initialized, returning" << std::endl;
    return 0; // Already initialized
  }

  std::cerr << "[PROTON] Creating rocprofiler context..." << std::endl;

  // Create context using dispatch layer
  auto status = rocprofiler::createContext<false>(&RocProfilerState::globalContext);
  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to create rocprofiler context: " << status << std::endl;
    return -1;
  }

  // NOTE: We use push/pop APIs for external correlation IDs instead of the callback service
  // The callback service has thread-local queue issues since externIdQueue is thread_local
  // but the callback runs on rocprofiler's internal thread.
  // Using push/pop in startOp/stopOp is more reliable.

  std::cerr << "[PROTON] Using push/pop APIs for external correlation (not callback service)" << std::endl;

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

  // Configure HIP API callback tracing to track operation enter/exit
  status = rocprofiler::configureCallbackTracingService<false>(
      RocProfilerState::globalContext,
      ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API,
      nullptr, 0,
      hipApiCallback,
      nullptr);

  if (status != ROCPROFILER_STATUS_SUCCESS) {
    std::cerr << "[PROTON] Failed to configure HIP API callback tracing: " << status << std::endl;
    return -1;
  }

  std::cerr << "[PROTON] Configured HIP API callback tracing" << std::endl;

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
  std::cerr << "[PROTON] toolInitCallback() completed successfully" << std::endl;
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
  std::cerr << "[PROTON] RocProfilerSDKProfiler::doStart() called" << std::endl;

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

void RocProfilerSDKProfiler::startOp(const Scope &scope) {
  // Call base class implementation to handle correlation tracking
  GPUProfiler<RocProfilerSDKProfiler>::startOp(scope);

  // Also push to rocprofiler's external correlation ID stack
  if (RocProfilerState::globalContext.handle != 0) {
    rocprofiler_thread_id_t thread_id;
    rocprofiler_get_thread_id(&thread_id);

    rocprofiler_user_data_t ext_corr_id;
    ext_corr_id.value = scope.scopeId;

    auto status = rocprofiler_push_external_correlation_id(
        RocProfilerState::globalContext,
        thread_id,
        ext_corr_id);

    if (status != ROCPROFILER_STATUS_SUCCESS) {
      static int error_count = 0;
      if (error_count++ < 5) {
        std::cerr << "[PROTON] Failed to push external correlation ID: " << status << std::endl;
      }
    } else {
      static int push_count = 0;
      if (push_count++ < 10) {
        std::cerr << "[PROTON] Pushed external correlation ID: " << scope.scopeId << std::endl;
      }
    }
  }
}

void RocProfilerSDKProfiler::stopOp(const Scope &scope) {
  // Pop from rocprofiler's external correlation ID stack
  if (RocProfilerState::globalContext.handle != 0) {
    rocprofiler_thread_id_t thread_id;
    rocprofiler_get_thread_id(&thread_id);

    rocprofiler_user_data_t ext_corr_id;

    auto status = rocprofiler_pop_external_correlation_id(
        RocProfilerState::globalContext,
        thread_id,
        &ext_corr_id);

    if (status != ROCPROFILER_STATUS_SUCCESS) {
      static int error_count = 0;
      if (error_count++ < 5) {
        std::cerr << "[PROTON] Failed to pop external correlation ID: " << status << std::endl;
      }
    }
  }

  // Call base class implementation to handle correlation tracking
  GPUProfiler<RocProfilerSDKProfiler>::stopOp(scope);
}

// Called when entering a proton.scope() - sets up correlation tracking
void RocProfilerSDKProfiler::enterScope(const Scope &scope) {
  // Add scope to stack for tracking current scope hierarchy
  this->threadState.scopeStack.push_back(scope);

  // Push to externIdQueue for correlation mapping
  this->correlation.pushExternId(scope.scopeId);

  // Push to rocprofiler's external correlation ID stack for GPU event correlation
  if (RocProfilerState::globalContext.handle != 0) {
    rocprofiler_thread_id_t thread_id;
    rocprofiler_get_thread_id(&thread_id);

    rocprofiler_user_data_t ext_corr_id;
    ext_corr_id.value = scope.scopeId;

    auto status = rocprofiler_push_external_correlation_id(
        RocProfilerState::globalContext,
        thread_id,
        ext_corr_id);

    if (status != ROCPROFILER_STATUS_SUCCESS) {
      std::cerr << "[PROTON] ERROR: Failed to push external correlation ID: " << status << std::endl;
    }
  }
}

// Called when exiting a proton.scope() - tears down correlation tracking
void RocProfilerSDKProfiler::exitScope(const Scope &scope) {
  // Pop from externIdQueue
  this->correlation.popExternId();

  // Pop from rocprofiler's external correlation ID stack
  if (RocProfilerState::globalContext.handle != 0) {
    rocprofiler_thread_id_t thread_id;
    rocprofiler_get_thread_id(&thread_id);

    rocprofiler_user_data_t ext_corr_id;

    auto status = rocprofiler_pop_external_correlation_id(
        RocProfilerState::globalContext,
        thread_id,
        &ext_corr_id);

    if (status != ROCPROFILER_STATUS_SUCCESS) {
      std::cerr << "[PROTON] ERROR: Failed to pop external correlation ID: " << status << std::endl;
    }
  }

  // Pop from scope stack
  if (!this->threadState.scopeStack.empty()) {
    this->threadState.scopeStack.pop_back();
  }
}

void RocProfilerSDKProfiler::doSetMode(
    const std::vector<std::string> &modeAndOptions) {
  auto mode = modeAndOptions[0];
  if (!mode.empty()) {
    throw std::invalid_argument(
        "[PROTON] RocProfilerSDKProfiler: unsupported mode: " + mode);
  }
}

} // namespace proton
