#include "Driver/GPU/RocProfilerApi.h"
#include "Driver/Dispatch.h"

namespace proton {

namespace rocprofiler {

// Context management
DEFINE_DISPATCH(ExternLibRocProfiler, createContext,
                rocprofiler_create_context, rocprofiler_context_id_t *)

DEFINE_DISPATCH(ExternLibRocProfiler, startContext, rocprofiler_start_context,
                rocprofiler_context_id_t)

DEFINE_DISPATCH(ExternLibRocProfiler, stopContext, rocprofiler_stop_context,
                rocprofiler_context_id_t)

// Buffer management
DEFINE_DISPATCH(ExternLibRocProfiler, createBuffer, rocprofiler_create_buffer,
                rocprofiler_context_id_t, size_t, size_t,
                rocprofiler_buffer_policy_t, rocprofiler_buffer_tracing_cb_t,
                void *, rocprofiler_buffer_id_t *)

DEFINE_DISPATCH(ExternLibRocProfiler, flushBuffer, rocprofiler_flush_buffer,
                rocprofiler_buffer_id_t)

// Tracing service configuration
DEFINE_DISPATCH(ExternLibRocProfiler, configureBufferTracingService,
                rocprofiler_configure_buffer_tracing_service,
                rocprofiler_context_id_t, rocprofiler_buffer_tracing_kind_t,
                rocprofiler_tracing_operation_t *, size_t,
                rocprofiler_buffer_id_t)

DEFINE_DISPATCH(ExternLibRocProfiler, configureCallbackTracingService,
                rocprofiler_configure_callback_tracing_service,
                rocprofiler_context_id_t, rocprofiler_callback_tracing_kind_t,
                rocprofiler_tracing_operation_t *, size_t,
                rocprofiler_callback_tracing_cb_t, void *)

// Query functions
DEFINE_DISPATCH(ExternLibRocProfiler, queryBufferTracingKindName,
                rocprofiler_query_buffer_tracing_kind_name,
                rocprofiler_buffer_tracing_kind_t, const char **, uint64_t *)

DEFINE_DISPATCH(ExternLibRocProfiler, queryBufferTracingKindOperationName,
                rocprofiler_query_buffer_tracing_kind_operation_name,
                rocprofiler_buffer_tracing_kind_t, uint32_t, const char **,
                uint64_t *)

// Thread management
DEFINE_DISPATCH(ExternLibRocProfiler, createCallbackThread,
                rocprofiler_create_callback_thread,
                rocprofiler_callback_thread_t *)

DEFINE_DISPATCH(ExternLibRocProfiler, assignCallbackThread,
                rocprofiler_assign_callback_thread, rocprofiler_buffer_id_t,
                rocprofiler_callback_thread_t)

// Registration
DEFINE_DISPATCH(ExternLibRocProfiler, forceConfiguration,
                rocprofiler_force_configure, rocprofiler_configure_func_t)

} // namespace rocprofiler

} // namespace proton
