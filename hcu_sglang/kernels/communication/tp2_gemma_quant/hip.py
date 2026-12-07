import ctypes


class _IpcHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_char * 64)]


class HipRuntime:
    def __init__(self):
        self.lib = ctypes.CDLL("libamdhip64.so")
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        size = ctypes.c_size_t
        for name, args in {
            "hipExtMallocWithFlags": [ctypes.POINTER(pointer), size, ctypes.c_uint],
            "hipMemset": [pointer, integer, size],
            "hipFree": [pointer],
            "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), pointer],
            "hipIpcOpenMemHandle": [ctypes.POINTER(pointer), _IpcHandle, ctypes.c_uint],
            "hipIpcCloseMemHandle": [pointer],
            "hipDeviceGetPCIBusId": [ctypes.c_char_p, integer, integer],
            "hipDeviceGetByPCIBusId": [ctypes.POINTER(integer), ctypes.c_char_p],
            "hipDeviceCanAccessPeer": [ctypes.POINTER(integer), integer, integer],
            "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor": [
                ctypes.POINTER(integer),
                pointer,
                integer,
                size,
            ],
        }.items():
            function = getattr(self.lib, name)
            function.restype = integer
            function.argtypes = args

    @staticmethod
    def check(status, operation):
        if status:
            raise RuntimeError(f"{operation} failed with HIP status {status}")

    def allocate(self, size):
        ptr = ctypes.c_void_p()
        hip_device_malloc_uncached = 3
        self.check(
            self.lib.hipExtMallocWithFlags(ctypes.byref(ptr), size, hip_device_malloc_uncached),
            "hipExtMallocWithFlags",
        )
        return ptr.value

    def export(self, ptr):
        handle = _IpcHandle()
        self.check(self.lib.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "hipIpcGetMemHandle")
        return bytes(handle)

    def open(self, handle):
        ptr = ctypes.c_void_p()
        hip_ipc_mem_lazy_enable_peer_access = 1
        self.check(
            self.lib.hipIpcOpenMemHandle(
                ctypes.byref(ptr),
                _IpcHandle.from_buffer_copy(handle),
                hip_ipc_mem_lazy_enable_peer_access,
            ),
            "hipIpcOpenMemHandle",
        )
        return ptr.value

    def pci_bus(self, device):
        bus = ctypes.create_string_buffer(32)
        self.check(
            self.lib.hipDeviceGetPCIBusId(bus, len(bus), device.index), "hipDeviceGetPCIBusId"
        )
        return bus.value

    def check_peer_access(self, device, peer_bus):
        peer = ctypes.c_int()
        self.check(
            self.lib.hipDeviceGetByPCIBusId(ctypes.byref(peer), peer_bus), "hipDeviceGetByPCIBusId"
        )
        available = ctypes.c_int()
        self.check(
            self.lib.hipDeviceCanAccessPeer(ctypes.byref(available), device.index, peer.value),
            "hipDeviceCanAccessPeer",
        )
        if not available.value:
            raise RuntimeError("device cannot directly access its TP peer")

    def occupancy(self, compiled, waves):
        compiled._init_handles()
        resident = ctypes.c_int()
        self.check(
            self.lib.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(resident),
                ctypes.c_void_p(compiled.function),
                waves * 64,
                compiled.metadata.shared,
            ),
            "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
        )
        return resident.value
