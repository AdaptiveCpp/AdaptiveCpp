# Limitations

## Unimplemented features 
The following is a (probably incomplete) list of features that are not yet implemented in hipSYCL
* hierarchical parallel for: flexible work group ranges are unsupported (hierarchical dispatch with ranges fixed at `parallel_for_work_group` invocation is supported).
* hierarchical parallel for: Within work group scope execution may not be limited to only one work item per group.
* hierarchical parallel for: Initializing variables in work group scope may not work correctly
* Images
* Error handling: wait_and_throw() and throw_asynchronous() do not invoke async handler
* 0-dimensional objects (e.g 0D accessors) are mostly unimplemented
* SYCL 1.2.1: Because hipSYCL is not based on OpenCL, all SYCL OpenCL interoperability features are unimplemented.
* Some relational functions such as `sycl::select` and `sycl::bitselect` are not yet implemented. Neither are the deprecated variants (overload 2) of `sycl::all` and `sycl::any`.
