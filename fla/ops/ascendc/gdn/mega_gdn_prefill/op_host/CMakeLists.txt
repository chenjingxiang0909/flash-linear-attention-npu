add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE mega_gdn_prefill_def.cpp)
    add_ops_compile_options(OP_NAME MegaGdnPrefill OPTIONS
        -DCATLASS_ARCH=2201 -I${OPS_ADV_CATLASS_INC})
endif()
add_modules_sources(OPTYPE mega_gdn_prefill ACLNNTYPE aclnn)
