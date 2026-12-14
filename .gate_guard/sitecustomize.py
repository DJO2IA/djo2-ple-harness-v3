"""Defense in depth; requires isolated OS namespace for hard isolation."""
import os
import socket
import ipaddress
if os.environ.get('PLE_BLOCK_EXTERNAL_NET') == '1':
    _Socket = socket.socket
    def local(host):
        try: return ipaddress.ip_address(host).is_loopback
        except (ValueError, TypeError): return host == 'localhost'
    def check(sock, address, bind=False):
        if sock.family == socket.AF_UNIX: return address
        if sock.family not in (socket.AF_INET, socket.AF_INET6): raise RuntimeError('NETWORK_FAMILY_BLOCKED')
        if not isinstance(address, tuple) or not address: raise RuntimeError('INVALID_ADDRESS')
        host = address[0]
        if bind and host in ('', '0.0.0.0', '::'): return address
        if not local(host): raise RuntimeError('EXTERNAL_NETWORK_BLOCKED')
        if host == 'localhost': return (('::1' if sock.family == socket.AF_INET6 else '127.0.0.1'), *address[1:])
        return address
    class GuardedSocket(_Socket):
        def connect(self, address): return super().connect(check(self,address))
        def connect_ex(self, address): return super().connect_ex(check(self,address))
        def bind(self, address): return super().bind(check(self,address,True))
        def sendto(self,data,*args):
            if len(args) not in (1,2): raise TypeError('invalid sendto arguments')
            return super().sendto(data,*args[:-1],check(self,args[-1]))
        if hasattr(_Socket,'sendmsg'):
            def sendmsg(self,buffers,ancdata=(),flags=0,address=None):
                if address is None: return super().sendmsg(buffers,ancdata,flags)
                return super().sendmsg(buffers,ancdata,flags,check(self,address))
    _resolve = socket.getaddrinfo
    def resolve(host,port,*args,**kwargs):
        if host is not None and not local(host): raise RuntimeError('EXTERNAL_DNS_BLOCKED')
        if host == 'localhost': host = '::1' if (args and args[0]==socket.AF_INET6) or kwargs.get('family')==socket.AF_INET6 else '127.0.0.1'
        result = _resolve(host,port,*args,**kwargs)
        if any(not local(row[4][0]) for row in result): raise RuntimeError('NON_LOOPBACK_RESOLUTION_BLOCKED')
        return result
    def hostbyname(host):
        if not local(host): raise RuntimeError('EXTERNAL_DNS_BLOCKED')
        ip = '127.0.0.1' if host=='localhost' else str(ipaddress.IPv4Address(host))
        return ip
    def hostbyname_ex(host): return (host, [], [hostbyname(host)])
    def hostbyaddr(host):
        if not local(host): raise RuntimeError('EXTERNAL_DNS_BLOCKED')
        return ('localhost', [], ['127.0.0.1' if host=='localhost' else str(host)])
    socket.socket=GuardedSocket
    socket.getaddrinfo=resolve
    socket.gethostbyname=hostbyname
    socket.gethostbyname_ex=hostbyname_ex
    socket.gethostbyaddr=hostbyaddr
