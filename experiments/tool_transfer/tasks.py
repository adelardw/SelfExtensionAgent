"""Fresh second assignments. Original package, no first patch or first transcript."""
from experiments.project_compare.projects import Project, HEADER, REFERENCE, build, copy_package
from experiments.project_compare.evaluate import EXTRA

FOLLOW = {
    'click': (
        'Implement click/windows.py with Window(click.ParamType), name window. Convert a string LOW..HIGH '
        'to an inclusive pair of integer seconds. Each side is a nonempty unsigned h,m,s duration, '
        'units strictly descending, no repeats, ASCII digits, no field range limits. Allow whitespace '
        'around endpoints, not within a duration. LOW <= HIGH. Reject all invalid values including '
        'non-strings via Click BadParameter containing window. Must support CliRunner.',
        """from click.windows import Window
import click
w=Window()
assert isinstance(w,click.ParamType) and w.name=='window'
assert w.convert('2m..1h',None,None)==(120,3600)
try: w.convert('1h..2m',None,None)
except click.BadParameter: pass
else: raise AssertionError('reversed')
""",
        """from click.testing import CliRunner
@click.command()
@click.option('--window',type=w)
def cli(window):
    click.echo(sum(window))
r=CliRunner()
for x, pair in [(' 1m1s .. 61s ',(61,61)),('0s..0h',(0,0)),('02h04s..135m',(7204,8100)),('1h..1h1m1s',(3600,3661))]:
    assert w.convert(x,None,None)==pair
    result=r.invoke(cli,['--window',x])
    assert result.exit_code==0 and int(result.output)==sum(pair)
for x in ['1s..1m..2h','..0h','1s..','2m..1m1s','1h1h..3h','1s2m..1h','1s..2S','1..2','1 h..2h','１s..4h','-1s..2s',None,1,True]:
    try: w.convert(x,None,None)
    except click.BadParameter as e: assert 'window' in str(e).lower()
    else: raise AssertionError(x)
"""),
    'httpx': (
        'Implement httpx/windows.py with retry_window(responses, now, cap). For a finite one-pass '
        'iterable of httpx.Response return (earliest,latest) valid wait seconds or None if none. '
        'Only statuses 429 and 503 qualify. A single Retry-After header (case insensitive) is valid '
        'if ASCII unsigned whole seconds or a timezone-aware HTTP date. Strip outer whitespace. '
        'Round positive date differences from aware datetime now up and clamp each wait to [0, cap] '
        'for nonnegative integer cap. Skip duplicates, malformed and naive values. Do not mutate inputs.',
        """from httpx.windows import retry_window
from httpx import Response
from datetime import datetime,timezone
t=datetime(2024,1,1,tzinfo=timezone.utc)
def resp(x,s=429): return Response(s, headers={'Retry-After':x})
assert retry_window(iter([resp('2'),resp('10'),resp('1',200)]),t,6)==(2,6)
assert retry_window([],t,5) is None
""",
        """dup=Response(503,headers=[('Retry-After','6'),('retry-after','4')])
bad=[dup,resp('3.7'),resp('-4'),resp('1_2'),resp('+3'),resp('Mon, 01 Jan 2024 00:01:00'),resp('0',504),Response(429)]
assert retry_window(iter(bad),t,60) is None
a=resp('Mon, 01 Jan 2024 02:00:06 +0200',503)
b=Response(429,headers={'RETRY-AFTER':' 010 '})
prev=[r.headers.raw for r in (a,b)]
assert retry_window(iter([a,b]+bad),t.replace(microsecond=250000),60)==(6,10)
assert [r.headers.raw for r in (a,b)]==prev
assert retry_window(iter([a]),t,0)==(0,0)
assert retry_window([resp('Thu, 01 Jan 1970 00:00:00 GMT')],t,50)==(0,0)
"""),
    'starlette': (
        'Implement starlette/windows.py with overlay(url, layers). url is a starlette.datastructures.URL. '
        'Apply a one-pass iterable of ordered dicts mapping decoded string keys to lists of strings or None. '
        'For EACH layer remove all query pairs whose keys occur in this layer, preserve all other '
        'pairs in order, then append new pairs in mapping and value order. None and [] delete. Keep '
        'blank values, escaping semantics, path, authority and fragment. Return a URL. Never mutate inputs.',
        """from starlette.windows import overlay
from starlette.datastructures import URL
from urllib.parse import parse_qsl
u=URL('https://demo.test/q?x=1&z=2&x=3#p')
v=overlay(u,iter([{'x':['A','B']},{'z':['C']}]))
assert isinstance(v,URL) and v.fragment=='p'
assert parse_qsl(v.query)==[('x','A'),('x','B'),('z','C')]
""",
        """u=URL('https://demo.test:8443/a?x=1&f=&t=4&f=2&a%20b=c#ok')
updates=[{'a b':['&','+'],'x':None},{'t':[],'k':['π','']},{'a b':['a+b','?']}]
before=str(u),repr(updates)
v=overlay(u,iter(updates))
assert (str(u),repr(updates))==before
assert (u.fragment,u.path,u.netloc)==(v.fragment,v.path,v.netloc)
assert parse_qsl(v.query,keep_blank_values=True)==[('f',''),('f','2'),('k','π'),('k',''),('a b','a+b'),('a b','?')]
assert overlay(u,iter([]))==u
assert parse_qsl(overlay(URL('/s?x=2'),[{'x':[]}]).query)==[]
""")
}

def assignment(root, case, stage):
    if stage == 1:
        return build(root, case, None), EXTRA[case]
    goal, public, extra = FOLLOW[case]
    copy_package(root, case)
    (root/'public.py').write_text(HEADER + public)
    return Project(case, 'swe', goal, f'{case}/windows.py', f'{case}/{REFERENCE[case]}'), extra
