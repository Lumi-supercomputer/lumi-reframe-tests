import os
import reframe as rfm
import reframe.utility.sanity as sn
from reframe.core.backends import getlauncher
from reframe.utility.osext import cray_cdt_version

@rfm.simple_test
class rccl_test_allreduce(rfm.RegressionTest):
    descr = 'Compile and run rccl-test'
    build_system = 'CMake'
    repo_name = 'rccl-tests'
    valid_systems = ['lumi:gpu']
    valid_prog_environs = ['builtin']
    modules =['aws-ofi-nccl/1.23.0-rocm']
    num_tasks = 16
    num_tasks_per_node = 8
    num_gpus_per_node = 8
    executable_opts = ['-b 2M', '-e 2048M', '-f 2', '-g 1', '-z 1', '-t 1', '-R 1', '-n 80', '-w 5', '-d float']
    executable = 'build/all_reduce_perf'
    exclusive_access = True

    perf_relative = variable(float, value=0.0, loggable=True)

    reference = {
        'lumi:gpu': {
            'busbw': (85.00, -0.05, None, 'GB/s'),
            #'algbw': (45.00, -0.05, None, 'GB/s'),
        }
    }

    @run_before('compile')
    def set_compiler_flags(self):
        self.sourcesdir = f'https://github.com/ROCmSoftwarePlatform/{self.repo_name}'
        self.build_system.builddir = 'build'
        self.build_system.flags_from_environ= False
        self.build_system.config_opts = ['-DCMAKE_C_COMPILER=${ROCM_PATH}/bin/amdclang', '-DCMAKE_CXX_COMPILER=${ROCM_PATH}/bin/amdclang++', '-DUSE_MPI=ON', '-DAMDGPU_TARGETS="gfx90a"', '-DGPU_TARGETS="gfx90a"', '-DROCM_PATH=${ROCM_PATH}', '-DCMAKE_PREFIX_PATH=${ROCM_PATH}/lib/cmake/hip'] 
        self.build_system.build_opts = ['VERBOSE=1', '-j8']

    @run_after('init')
    def set_variables(self):
        self.env_vars = {
            'NCCL_DEBUG': 'WARN',
            'NCCL_SOCKET_IFNAME': 'hsn0,hsn1,hsn2,hsn3',
            'NCCL_NET_GDR_LEVEL': '3',
            'NCCL_DMABUF_ENABLE': '1',
            'NCCL_NET_PLUGIN': 'librccl-net-ofi.so',
            'FI_CXI_DISABLE_HOST_REGISTER': '1',
            'FI_MR_CACHE_MONITOR': 'kdreg2',
        }
    
    @run_before('run')
    def set_cpu_binding(self):
         self.job.launcher.options = ['--cpu-bind="mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000"']

    @sanity_function
    def check_last_line(self):
        return sn.assert_found(r'Avg bus bandwidth', self.stdout)

    @performance_function('GB/s')
    def busbw(self):
        return sn.extractsingle(
            r'^\s+134217728.+\s+(?P<busbw>\S+)\s+\S+$',
            self.stdout, 'busbw', float
        )

    #@performance_function('GB/s')
    #def algbw(self):
    #    return sn.extractsingle(
    #        r'^\s+134217728.+\s+(?P<algbw>\S+)\s+\S+\s+\S+$',
    #        self.stdout, 'algbw', float
    #    )

    @run_after('performance')
    def higher_the_better(self):
        perf_var = 'busbw'
        key_str = self.current_partition.fullname+':'+perf_var
        try:
            found = self.perfvalues[key_str]
        except KeyError:
            return None

        if self.perfvalues[key_str][1] != 0:
            self.perf_relative = ((self.perfvalues[key_str][0]-self.perfvalues[key_str][1])/self.perfvalues[key_str][1])
