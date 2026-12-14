import unittest, socket, os, sys, tempfile
class Tests(unittest.TestCase):
 def test_loaded(self):
  self.assertEqual(os.environ.get('PLE_BLOCK_EXTERNAL_NET'),'1'); self.assertEqual(socket.socket.__name__,'GuardedSocket'); self.assertEqual(os.path.realpath(sys.modules['sitecustomize'].__file__),os.path.realpath(os.path.join(os.path.dirname(__file__),'.gate_guard','sitecustomize.py')))
 def test_tcp(self):
  with socket.socket() as s:
   s.bind(('0.0.0.0',0)); s.listen(); s.settimeout(1)
   with socket.create_connection(('127.0.0.1',s.getsockname()[1]),1) as c:
    c.sendall(b'ok'); a,_=s.accept()
    with a: self.assertEqual(a.recv(2),b'ok')
 def test_udp(self):
  with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as c:
   s.bind(('127.0.0.1',0)); s.settimeout(1); c.sendto(b'ok',s.getsockname()); self.assertEqual(s.recv(2),b'ok')
   c.sendmsg([b'hi'],[],0,s.getsockname()); self.assertEqual(s.recv(2),b'hi')
   for f in [lambda:c.sendto(b'x',('198.51.100.1',53)),lambda:c.sendmsg([b'x'],[],0,('198.51.100.1',53))]:
    with self.assertRaises(RuntimeError): f()
 def test_external(self):
  with socket.socket() as s:
   for f in [s.connect,s.connect_ex,s.bind]:
    with self.assertRaises(RuntimeError): f(('198.51.100.1',80))
 def test_dns(self):
  for f in [lambda:socket.getaddrinfo('example.com',80),lambda:socket.gethostbyname('example.com'),lambda:socket.gethostbyname_ex('example.com'),lambda:socket.gethostbyaddr('198.51.100.1')]:
   with self.assertRaises(RuntimeError): f()
  self.assertEqual(socket.gethostbyname('localhost'),'127.0.0.1')
 def test_ipv6(self):
  with socket.socket(socket.AF_INET6) as s:
   s.bind(('::',0)); s.listen(); s.settimeout(1)
   with socket.socket(socket.AF_INET6) as c:
    c.settimeout(1); c.connect(('::1',s.getsockname()[1])); a,_=s.accept(); a.close()
    with self.assertRaises(RuntimeError): c.connect(('2001:db8::1',80))
 def test_unix(self):
  with tempfile.TemporaryDirectory() as d, socket.socket(socket.AF_UNIX) as s, socket.socket(socket.AF_UNIX) as c:
   s.bind(d+'/s'); s.listen(); s.settimeout(1); c.connect(d+'/s'); a,_=s.accept(); a.close()
if __name__=='__main__': unittest.main(verbosity=2)
