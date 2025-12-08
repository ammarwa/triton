#ifndef PROTON_DRIVER_GPU_ROCPROFILER_API_H_
#define PROTON_DRIVER_GPU_ROCPROFILER_API_H_

#include "Driver/Dispatch.h"

// Include HSA headers before rocprofiler-sdk to avoid conflicts
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

#include <rocprofiler-sdk/rocprofiler.h>
#include <rocprofiler-sdk/registration.h>

namespace proton {

namespace rocprofiler {

struct ExternLibRocProfiler : public ExternLibBase {
  using RetType = rocprofiler_status_t;
  static constexpr const char *name = "librocprofiler-sdk.so";
  static constexpr const char *symbolName = "rocprofiler_get_version";
  static constexpr const char *pathEnv{};
  static constexpr RetType success = ROCPROFILER_STATUS_SUCCESS;
  static inline void *lib = nullptr;
};

// Context management
template <bool CheckSuccess>
rocprofiler_status_t createContext(rocprofiler_context_id_t *context);

template <bool CheckSuccess>
rocprofiler_status_t startContext(rocprofiler_context_id_t context);

template <bool CheckSuccess>
rocprofiler_status_t stopContext(rocprofiler_context_id_t context);

// Buffer management
template <bool CheckSuccess>
rocprofiler_status_t
createBuffer(rocprofiler_context_id_t context, size_t size, size_t watermark,
             rocprofiler_buffer_policy_t policy,
             rocprofiler_buffer_tracing_cb_t callback, void *callback_data,
             rocprofiler_buffer_id_t *buffer_id);

template <bool CheckSuccess>
rocprofiler_status_t flushBuffer(rocprofiler_buffer_id_t buffer_id);

// Tracing service configuration
template <bool CheckSuccess>
rocprofiler_status_t configureBufferTracingService(
    rocprofiler_context_id_t context,
    rocprofiler_buffer_tracing_kind_t kind,
    rocprofiler_tracing_operation_t *operations, size_t operations_count,
    rocprofiler_buffer_id_t buffer_id);

template <bool CheckSuccess>
rocprofiler_status_t configureCallbackTracingService(
    rocprofiler_context_id_t context,
    rocprofiler_callback_tracing_kind_t kind,
    rocprofiler_tracing_operation_t *operations, size_t operations_count,
    rocprofiler_callback_tracing_cb_t callback, void *callback_data);

// Query functions
template <bool CheckSuccess>
rocprofiler_status_t queryBufferTracingKindName(
    rocprofiler_buffer_tracing_kind_t kind, const char **name,
    uint64_t *name_len);

template <bool CheckSuccess>
rocprofiler_status_t
queryBufferTracingKindOperationName(rocprofiler_buffer_tracing_kind_t kind,
                                    uint32_t operation, const char **name,
                                    uint64_t *name_len);

// Thread management
template <bool CheckSuccess>
rocprofiler_status_t
createCallbackThread(rocprofiler_callback_thread_t *thread);

template <bool CheckSuccess>
rocprofiler_status_t
assignCallbackThread(rocprofiler_buffer_id_t buffer_id,
                     rocprofiler_callback_thread_t thread);

// Registration
template <bool CheckSuccess>
rocprofiler_status_t
forceConfiguration(rocprofiler_configure_func_t configure_func);

} // namespace rocprofiler

} // namespace proton

#endif // PROTON_DRIVER_GPU_ROCPROFILER_API_H_
