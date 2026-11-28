project(
    'Vulkan-Project',
    'c',
    'cpp',
    version: '1.0.0',
    default_options: ['cpp_std=c++20', 'default_library=static', 'b_ndebug=if-release'],
)

cpp_compiler = meson.get_compiler('cpp')

add_project_arguments('-DGLM_FORCE_DEFAULT_ALIGNED_GENTYPES', '-DGLM_FORCE_DEPTH_ZERO_TO_ONE', '-DJPH_PROFILE_ENABLED=0', '-DJPH_DEBUG_RENDERER=0', '-DJPH_FLOATING_POINT_EXCEPTIONS_ENABLED=0', '-DGLFW_INCLUDE_VULKAN', language: 'cpp')

if cpp_compiler.get_id() == 'gcc'
    add_global_arguments('-std=gnu++20', language: 'cpp')
elif cpp_compiler.get_id() == 'msvc'
    add_global_arguments('/W2', language: 'cpp')
endif

cpp_dir = 'src/'

cpp_sources = [
    cpp_dir + 'main.cc',

    cpp_dir + 'draw_funcs.cc',
    cpp_dir + 'applicationInitFunctions.cc',
    cpp_dir + 'initUtilities.cc',
    cpp_dir + 'vulkan_utils.cc',
    
    cpp_dir + 'model.cc',
    cpp_dir + 'text_manager.cc',
    cpp_dir + 'camera.cpp',
    cpp_dir + 'ffx-mgr.cc',
    cpp_dir + 'nrd_mgr.cc',
    cpp_dir + 'modular_denoiser_backend.cc',
    cpp_dir + 'jolt_physics.cc',
    cpp_dir + 'skin.cc',
    cpp_dir + 'sun_calc.cc',
    cpp_dir + 'logic_engine.cc'
]

sources = cpp_sources
vulkan_dep = dependency('vulkan')

glfw_dep = dependency('glfw3')
glm_dep = dependency('glm')

tinygltf_dep = dependency('tinygltf')

jolt_dep = dependency('Jolt')

imgui_dep = dependency('imgui')

nlohmann_json_dep = dependency('nlohmann_json', required: true)

dxc = find_program('dxc', required: true)
cmake = import('cmake')
nrd_opts = cmake.subproject_options()
nrd_opts.add_cmake_defines({
    'NRD_STATIC_LIBRARY': 'ON',
    'NRD_EMBEDS_DXIL_SHADERS': 'OFF',
    'NRD_EMBEDS_DXBC_SHADERS': 'OFF',
    'NRD_EMBEDS_SPIRV_SHADERS': 'ON',
    'NRD_SUPPORTS_QUAD_INTRINSICS': 'OFF',
    'SHADERMAKE_TOOL': 'OFF',
    'SHADERMAKE_FIND_DXC': 'OFF',
    'SHADERMAKE_FIND_DXC_VK': 'ON',
    'SHADERMAKE_DXC_VK_PATH': dxc.full_path(),
})
nrd_proj = cmake.subproject('nrd', options: nrd_opts)
nrd_dep = nrd_proj.dependency('NRD')
nrd_shader_inc = meson.project_source_root() / 'subprojects/nrd/Shaders'

fs = import('fs')
dlss_root = meson.project_source_root() / 'third_party/dlss'
dlss_lib_dir = dlss_root / 'lib/Linux_x86_64'
dlss_deps = []
dlss_inc = []

if get_option('enable_dlss').enabled() or (get_option('enable_dlss').auto() and fs.is_dir(dlss_root))
    ngx_lib = cpp_compiler.find_library('nvsdk_ngx', dirs: [dlss_lib_dir], static: true, required: get_option('enable_dlss'))
    dl_dep = cpp_compiler.find_library('dl', required: true)
    if ngx_lib.found()
        dlss_deps = [ngx_lib, dl_dep]
        dlss_inc = [include_directories('third_party/dlss/include')]
        add_project_arguments('-DENABLE_DLSS=1', language: 'cpp')
        sources += [cpp_dir + 'dlss_rr_backend.cc']
    endif
endif

include_dir = include_directories('Include')

executable(
    'main',
    sources: sources,
    include_directories: [include_dir, dlss_inc],
    dependencies: [vulkan_dep, glfw_dep, glm_dep, tinygltf_dep, jolt_dep, imgui_dep, nlohmann_json_dep, nrd_dep, dlss_deps],
)

slangc = find_program('slangc', required: true)

custom_target(
    'compile_slang_shader',
    input: 'res/shaders/pbr.slang',
    output: 'shader.spv',
    depend_files: files('res/shaders/compute/cloud_common.slang', 'res/shaders/rt_common.slang'),
    command: [
        slangc,
        '@INPUT@',
        '-I', nrd_shader_inc,
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'vertMain',
        '-entry', 'fragMain',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_background',
    input: 'res/shaders/background.slang',
    output: 'background.spv',
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'vertMain',
        '-entry', 'fragMain',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_composition',
    input: 'res/shaders/compute/composition.slang',
    output: 'composition.spv',
    command: [
        slangc,
        '@INPUT@',
        '-I', nrd_shader_inc,
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_reflections',
    input: 'res/shaders/compute/reflections.slang',
    output: 'reflections.spv',
    depend_files: files('res/shaders/rt_common.slang'),
    command: [
        slangc,
        '@INPUT@',
        '-I', nrd_shader_inc,
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_gi',
    input: 'res/shaders/compute/gi.slang',
    output: 'gi.spv',
    depend_files: files('res/shaders/rt_common.slang'),
    command: [
        slangc,
        '@INPUT@',
        '-I', nrd_shader_inc,
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_skinning',
    input: 'res/shaders/compute/skinning.slang',
    output: 'skinning.spv',
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_sky_prefilter',
    input: 'res/shaders/compute/sky_prefilter.slang',
    output: 'sky_prefilter.spv',
    depend_files: files('res/shaders/compute/clouds.slang', 'res/shaders/compute/cloud_common.slang'),
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

ffx_shaders = [
    'prefilter',
    'reprojection',
    'resolve_temporal'
]

foreach shader : ffx_shaders
    custom_target(
        'compile_slang_' + shader,
        input: 'res/shaders/ffx/' + shader + '.slang',
        output: shader + '.spv',
        depend_files: files(
            'Include/ffx-reflection-dnsr/ffx_denoiser_reflections_common.h',
            'Include/ffx-reflection-dnsr/ffx_denoiser_reflections_config.h',
            'Include/ffx-reflection-dnsr/ffx_denoiser_reflections_prefilter.h',
            'Include/ffx-reflection-dnsr/ffx_denoiser_reflections_reproject.h',
            'Include/ffx-reflection-dnsr/ffx_denoiser_reflections_resolve_temporal.h',
        ),
        command: [
            slangc,
            '@INPUT@',
            '-I', meson.project_source_root(),
            '-target', 'spirv',
            '-profile', 'spirv_1_4',
            '-emit-spirv-directly',
            '-fvk-use-entrypoint-name',
            '-entry', 'main',
            '-o', '@OUTPUT@',
        ],
        build_by_default: true,
    )
endforeach

custom_target(
    'compile_slang_transmissive',
    input: 'res/shaders/transmissive.slang',
    output: 'transmissive.spv',
    depend_files: files('res/shaders/compute/cloud_common.slang', 'res/shaders/rt_common.slang'),
    command: [
        slangc,
        '@INPUT@',
        '-I', nrd_shader_inc,
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'vertMain',
        '-entry', 'fragMain',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_tonemap',
    input: 'res/shaders/compute/tonemap.slang',
    output: 'tonemap.spv',
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_blur_mips',
    input: 'res/shaders/compute/blur_mips.slang',
    output: 'blur_mips.spv',
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_pre_dlss_combine',
    input: 'res/shaders/compute/pre_dlss_combine.slang',
    output: 'pre_dlss_combine.spv',
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-I', nrd_shader_inc,
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)

custom_target(
    'compile_slang_post_dlss_tonemap',
    input: 'res/shaders/compute/post_dlss_tonemap.slang',
    output: 'post_dlss_tonemap.spv',
    command: [
        slangc,
        '@INPUT@',
        '-target', 'spirv',
        '-profile', 'spirv_1_4',
        '-I', nrd_shader_inc,
        '-emit-spirv-directly',
        '-fvk-use-entrypoint-name',
        '-entry', 'main',
        '-o', '@OUTPUT@',
    ],
    build_by_default: true,
)
