#ifndef PROTON_PROFILER_ROCPROFILER_SDK_PROFILER_H_
#define PROTON_PROFILER_ROCPROFILER_SDK_PROFILER_H_

#include "Profiler/GPUProfiler.h"

// Include rocprofiler types for friend declarations
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include <rocprofiler-sdk/rocprofiler.h>

namespace proton {

// Forward declare the callback functions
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

class RocProfilerSDKProfiler : public GPUProfiler<RocProfilerSDKProfiler> {
public:
  RocProfilerSDKProfiler();
  virtual ~RocProfilerSDKProfiler();

private:
  struct RocProfilerSDKProfilerPimpl;

  virtual void
  doSetMode(const std::vector<std::string> &modeAndOptions) override;

  // Friend declarations for callbacks that need to access private members
  friend void bufferTracingCallback(rocprofiler_context_id_t,
                                     rocprofiler_buffer_id_t,
                                     rocprofiler_record_header_t **, size_t,
                                     void *, uint64_t);
  friend void codeObjectCallback(rocprofiler_callback_tracing_record_t,
                                  rocprofiler_user_data_t *, void *);
  friend void hipApiCallback(rocprofiler_callback_tracing_record_t,
                             rocprofiler_user_data_t *, void *);
};

} // namespace proton

#endif // PROTON_PROFILER_ROCPROFILER_SDK_PROFILER_H_
