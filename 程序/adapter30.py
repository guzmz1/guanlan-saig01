import ctypes as ct, uuid
def discrete():
    # Enumerate DXGI adapters in the order used by DirectML.
    p=ct.c_void_p
    def call(obj,index,signature,*args):
        method=ct.cast(obj,ct.POINTER(ct.POINTER(p))).contents[index]
        return ct.WINFUNCTYPE(ct.c_long,p,*signature)(method)(obj,*args)
    factory=p()
    guid=ct.create_string_buffer(uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    if ct.windll.dxgi.CreateDXGIFactory1(guid,ct.byref(factory))!=0:return
    try:
        for idx in range(16):
            device=p()
            if call(factory,12,[ct.c_uint,ct.POINTER(p)],idx,ct.byref(device))!=0:break
            try:
                desc=ct.create_unicode_buffer(512)
                if call(device,10,[p],desc)==0:
                    name=desc.value
                    if 'nvidia' in name.lower() or 'radeon rx' in name.lower():return idx,name
            finally:call(device,2,[])
    finally:call(factory,2,[])
