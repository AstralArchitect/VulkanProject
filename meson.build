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

# Meson does not propagate PRIVATE include directories from CMake subprojects.
# NRD generates .spirv.h files in _Shaders/ (PRIVATE include), but its sources
# include them without a path. Copy them into Include/ which is PUBLIC.
nrd_spirv_copy = custom_target(
    'nrd_spirv_copy',
    input: nrd_proj.target('NRDShaders'),
    output: 'nrd_spirv_copied.stamp',
    command: [
        'sh', '-c',
        'cp ' + meson.project_source_root() / 'subprojects/nrd/_Shaders' / '*.spirv.h ' +
        meson.project_source_root() / 'subprojects/nrd/Include' / '&& touch @OUTPUT@'
    ],
    build_by_default: true,
)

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

fsr_deps = []
fsr_inc = []
fsr3_sdk = meson.project_source_root() / 'third_party/FidelityFX-FSR3/sdk'
fsr4_kits = meson.project_source_root() / 'third_party/FidelityFX-SDK/Kits/FidelityFX'
fsr3_available = fs.is_dir(fsr3_sdk)
fsr4_available = host_machine.system() == 'windows' and fs.is_dir(fsr4_kits / 'signedbin')
fsr_requested = get_option('enable_fsr').enabled() or (get_option('enable_fsr').auto() and (fsr3_available or fsr4_available))

if fsr_requested
    if not fsr3_available and not fsr4_available
        error('FSR requested but the AMD SDK checkouts are missing. Run scripts/fetch_fsr_sdk.py first.')
    endif

    python = find_program('python3', required: true)
    add_project_arguments('-DENABLE_FSR=1', language: 'cpp')
    if fsr3_available
        add_project_arguments('-DENABLE_FSR3=1', language: 'cpp')
    endif
    if fsr4_available
        add_project_arguments('-DENABLE_FSR4=1', language: 'cpp')
    endif
    sources += [cpp_dir + 'fsr_backend.cc']

    if fsr3_available
        glslang = find_program('glslangValidator', required: true)
        fsr3_build_dir = meson.current_build_dir() / 'fsr3'
        fsr3_cxx = ' '.join(cpp_compiler.cmd_array())
        fsr3_script = meson.project_source_root() / 'scripts/generate_fsr3_shaders.py'
        fsr3_tracked_files = run_command(
            python, fsr3_script, '--list-dependencies', check: true,
        ).stdout().strip().split('\n')
        configure_file(
            input: fsr3_tracked_files,
            output: 'fsr3_generation.h',
            command: [
                python,
                fsr3_script,
                '--build-dir', fsr3_build_dir,
                '--cxx', fsr3_cxx,
                '--glslang', glslang.full_path(),
                '--stamp', '@OUTPUT@',
            ],
        )

        fsr3_inc = [
            include_directories('tools'),
            include_directories('third_party/FidelityFX-FSR3/sdk/include'),
            include_directories('third_party/FidelityFX-FSR3/sdk/include/FidelityFX/gpu'),
            include_directories('third_party/FidelityFX-FSR3/sdk/src'),
            include_directories('third_party/FidelityFX-FSR3/sdk/src/shared'),
            include_directories('third_party/FidelityFX-FSR3/sdk/src/backends/shared'),
            include_directories('third_party/FidelityFX-FSR3/sdk/src/backends/vk'),
            include_directories('third_party/FidelityFX-FSR3/sdk/src/components'),
            include_directories('third_party/FidelityFX-FSR3/sdk/src/components/fsr3upscaler'),
            include_directories('fsr3/generated'),
        ]
        fsr3_sources = [
            fsr3_sdk / 'src/shared/ffx_assert.cpp',
            fsr3_sdk / 'src/shared/ffx_message.cpp',
            fsr3_sdk / 'src/shared/ffx_breadcrumbs_list.cpp',
            fsr3_sdk / 'src/shared/ffx_object_management.cpp',
            fsr3_sdk / 'src/backends/shared/ffx_shader_blobs.cpp',
            fsr3_sdk / 'src/backends/shared/blob_accessors/ffx_fsr3upscaler_shaderblobs.cpp',
            fsr3_sdk / 'src/backends/vk/ffx_vk.cpp',
            fsr3_sdk / 'src/components/fsr3upscaler/ffx_fsr3upscaler.cpp',
        ]
        fsr3_lib = static_library(
            'fsr3',
            fsr3_sources,
            include_directories: fsr3_inc,
            cpp_args: [
                '-DFFX_API_VK=1',
                '-DFFX_FSR3UPSCALER',
                '-DFFX_GCC',
                '-DFFX_CPP',
                '-Wno-deprecated-declarations',
                '-include', meson.project_source_root() / 'tools/fsr3_compat.h',
            ],
            dependencies: [vulkan_dep],
        )
        fsr_deps += [declare_dependency(link_with: fsr3_lib, include_directories: fsr3_inc)]
        fsr_inc += fsr3_inc
    endif

    if fsr4_available
        sources += [cpp_dir + 'fsr4_backend.cc']
        fsr4_inc = [
            include_directories('third_party/FidelityFX-SDK/Kits/FidelityFX/api/include'),
            include_directories('third_party/FidelityFX-SDK/Kits/FidelityFX/upscalers/include'),
        ]
        fsr_inc += fsr4_inc
        foreach dll : ['amd_fidelityfx_loader_vk.dll', 'amd_fidelityfx_upscaler_vk.dll']
            custom_target(
                'deploy_' + dll,
                input: fsr4_kits / 'signedbin' / dll,
                output: dll,
                command: [python, '-c', 'import shutil, sys; shutil.copy2(sys.argv[1], sys.argv[2])', '@INPUT@', '@OUTDIR@'],
                build_by_default: true,
            )
        endforeach
    endif
endif

include_dir = include_directories('Include')

executable(
    'main',
    sources: sources,
    include_directories: [include_dir, dlss_inc, fsr_inc],
    dependencies: [vulkan_dep, glfw_dep, glm_dep, tinygltf_dep, jolt_dep, imgui_dep, nlohmann_json_dep, nrd_dep, dlss_deps, fsr_deps],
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
    'compile_slang_fsr_prepare',
    input: 'res/shaders/compute/fsr_prepare.slang',
    output: 'fsr_prepare.spv',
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
