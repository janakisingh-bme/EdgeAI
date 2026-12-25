# Ten canonical int8 artifacts: five architectures, baseline and improved.
# The training seed defaults to 42 and can be overridden through the CMake
# cache (HAR6_SEED) so a board can be built for another seed's artifacts.
# Optional NAME=PATH entries can be supplied through the CMake cache (for
# example, trained experimental candidates) without editing this file.
# Names must match the device sweep's <model>_<variant> convention.
set(HAR6_SEED "42" CACHE STRING
    "Training seed whose int8 artifacts are embedded")
if(NOT HAR6_SEED MATCHES "^[0-9]+$")
    message(FATAL_ERROR "HAR6_SEED must be a non-negative integer, got '${HAR6_SEED}'")
endif()
set(HAR6_BAUD "921600" CACHE STRING "UART0 protocol baud rate")
if(NOT HAR6_BAUD MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "HAR6_BAUD must be a positive integer, got '${HAR6_BAUD}'")
endif()
set(HAR6_MODEL_PAIRS
    "dws_cnn_baseline=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/baseline/dws_cnn/seed${HAR6_SEED}/int8.tflite"
    "dws_cnn_improved=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/improved/dws_cnn/seed${HAR6_SEED}/int8.tflite"
    "res_se_cnn_baseline=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/baseline/res_se_cnn/seed${HAR6_SEED}/int8.tflite"
    "res_se_cnn_improved=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/improved/res_se_cnn/seed${HAR6_SEED}/int8.tflite"
    "cnn_gru_baseline=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/baseline/cnn_gru/seed${HAR6_SEED}/int8.tflite"
    "cnn_gru_improved=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/improved/cnn_gru/seed${HAR6_SEED}/int8.tflite"
    "dilated_tcn_baseline=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/baseline/dilated_tcn/seed${HAR6_SEED}/int8.tflite"
    "dilated_tcn_improved=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/improved/dilated_tcn/seed${HAR6_SEED}/int8.tflite"
    "ms_dws_tcn_baseline=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/baseline/ms_dws_tcn/seed${HAR6_SEED}/int8.tflite"
    "ms_dws_tcn_improved=${CMAKE_CURRENT_LIST_DIR}/../../results/runs/improved/ms_dws_tcn/seed${HAR6_SEED}/int8.tflite"
)
set(HAR6_EXTRA_MODELS "" CACHE STRING
    "Semicolon-separated extra NAME=PATH int8 model artifacts to embed")
foreach(extra_model IN LISTS HAR6_EXTRA_MODELS)
    string(FIND "${extra_model}" "=" delimiter)
    if(delimiter LESS 1)
        message(FATAL_ERROR "Invalid HAR6_EXTRA_MODELS entry '${extra_model}'; expected NAME=PATH")
    endif()
    math(EXPR path_start "${delimiter} + 1")
    string(SUBSTRING "${extra_model}" ${path_start} -1 extra_path)
    if(extra_path STREQUAL "")
        message(FATAL_ERROR "Invalid HAR6_EXTRA_MODELS entry '${extra_model}'; path is empty")
    endif()
    list(APPEND HAR6_MODEL_PAIRS "${extra_model}")
endforeach()

# The artifacts are canonical under results/runs; embed them at configure time
# instead of duplicating the binaries in git.  add_custom_command is not
# available while IDF collects component requirements, hence execute_process.
set(HAR6_SCALERS "${CMAKE_CURRENT_LIST_DIR}/../../results/scalers.json")
set(HAR6_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")

# The CNN-GRU flatbuffer has a FILL with a non-constant dims tensor, which
# TFLM's reference kernel rejects even though the output shape is static.
# apply the documented patch before the dependency is compiled.
execute_process(
    COMMAND ${PYTHON} "${CMAKE_CURRENT_LIST_DIR}/../tools/patch_tflm.py"
    RESULT_VARIABLE har6_patch_result
    OUTPUT_VARIABLE har6_patch_output
    ERROR_VARIABLE har6_patch_error)
if(NOT har6_patch_result EQUAL 0)
    message(FATAL_ERROR "TFLM fill patch failed: ${har6_patch_result}\n"
                        "stdout=${har6_patch_output}\nstderr=${har6_patch_error}")
endif()

set(HAR6_MODEL_ARGS)
foreach(pair IN LISTS HAR6_MODEL_PAIRS)
    string(FIND "${pair}" "=" eq)
    string(SUBSTRING "${pair}" 0 ${eq} model_name)
    math(EXPR path_start "${eq} + 1")
    string(SUBSTRING "${pair}" ${path_start} -1 model_path)
    list(APPEND HAR6_MODEL_ARGS "--model" "${model_name}=${model_path}")
endforeach()

file(MAKE_DIRECTORY "${HAR6_GENERATED_DIR}")
execute_process(
    COMMAND ${PYTHON} "${CMAKE_CURRENT_LIST_DIR}/../tools/embed_models.py"
            --out-dir "${HAR6_GENERATED_DIR}"
            --scaler-json "${HAR6_SCALERS}"
            --seed "${HAR6_SEED}"
            ${HAR6_MODEL_ARGS}
    RESULT_VARIABLE har6_embed_result
    OUTPUT_VARIABLE har6_embed_output
    ERROR_VARIABLE har6_embed_error)
if(NOT har6_embed_result EQUAL 0)
    message(FATAL_ERROR "model embedding failed: ${har6_embed_result}\npython=${PYTHON}\nstdout=${har6_embed_output}\nstderr=${har6_embed_error}")
endif()

idf_component_register(SRCS "main.cc" "${HAR6_GENERATED_DIR}/model_data.cc"
                       INCLUDE_DIRS "." "${HAR6_GENERATED_DIR}")
target_compile_definitions(${COMPONENT_LIB} PRIVATE HAR6_BAUD=${HAR6_BAUD})

# Route TFLM's DebugLog() through __wrap_DebugLog so allocation errors reach
# the host instead of being dropped by the disabled console.
target_link_libraries(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=DebugLog")
