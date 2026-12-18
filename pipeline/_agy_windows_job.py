"""Contain a suspended evaluation worker, including its Python venv launcher."""
from __future__ import annotations

import ctypes
from ctypes import wintypes


CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002
_THREAD_QUERY_LIMITED_INFORMATION = 0x0800


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", wintypes.LONG),
        ("tpDeltaPri", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
    ]


_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
_kernel.CreateJobObjectW.restype = wintypes.HANDLE
_kernel.SetInformationJobObject.argtypes = [
    wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
]
_kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
_kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
for _open in (_kernel.OpenProcess, _kernel.OpenThread):
    _open.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _open.restype = wintypes.HANDLE
for _enumerate in (_kernel.Thread32First, _kernel.Thread32Next):
    _enumerate.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
_kernel.GetProcessIdOfThread.argtypes = [wintypes.HANDLE]
_kernel.GetProcessIdOfThread.restype = wintypes.DWORD
_kernel.ResumeThread.argtypes = [wintypes.HANDLE]
_kernel.CloseHandle.argtypes = [wintypes.HANDLE]


def _resume_worker(pid: int) -> None:
    # subprocess closes the primary thread handle. Reopen only the suspended
    # worker's thread, checking the owner again after opening the snapshot ID.
    snapshot = _kernel.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = _ThreadEntry(dwSize=ctypes.sizeof(_ThreadEntry))
        found = _kernel.Thread32First(snapshot, ctypes.byref(entry))
        while found:
            if entry.th32OwnerProcessID == pid:
                rights = _THREAD_SUSPEND_RESUME | _THREAD_QUERY_LIMITED_INFORMATION
                thread = _kernel.OpenThread(rights, False, entry.th32ThreadID)
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if _kernel.GetProcessIdOfThread(thread) != pid:
                        raise OSError("worker thread ownership changed")
                    if _kernel.ResumeThread(thread) != 1:
                        raise OSError("worker thread was not resumed")
                    return
                finally:
                    _kernel.CloseHandle(thread)
            found = _kernel.Thread32Next(snapshot, ctypes.byref(entry))
        raise OSError("suspended worker thread unavailable")
    finally:
        _kernel.CloseHandle(snapshot)


class WindowsWorkerJob:
    """Own the only handle to a job that kills the whole tree on close."""

    def __init__(self, pid: int):
        self._handle = _kernel.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = _ExtendedLimitInformation(LimitFlags=_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
            if not _kernel.SetInformationJobObject(
                self._handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(limits), ctypes.sizeof(limits),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            process = _kernel.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not _kernel.AssignProcessToJobObject(self._handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _kernel.CloseHandle(process)
            _resume_worker(pid)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._handle and not _kernel.CloseHandle(self._handle):
            raise ctypes.WinError(ctypes.get_last_error())
        self._handle = None
