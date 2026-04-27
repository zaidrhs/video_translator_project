import moviepy, pkgutil, sys
print('moviepy file:', getattr(moviepy, '__file__', None))
print('moviepy path:', getattr(moviepy, '__path__', None))
try:
    ims = list(pkgutil.iter_modules(moviepy.__path__))
    print('submodules:', [m.name for m in ims])
except Exception as e:
    print('error listing submodules:', e)
print('sys.path first entries:', sys.path[:5])
