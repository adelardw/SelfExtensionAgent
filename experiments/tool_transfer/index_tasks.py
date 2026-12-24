"""Independent, lower-complexity transfer control on real API inventories."""
import ast
from experiments.project_compare.projects import Project, HEADER, copy_package

FILES = {
    'click': ('types.py','testing.py','core.py','shell_completion.py'),
    'httpx': ('_exceptions.py','_client.py','_models.py','_auth.py'),
    'starlette': ('datastructures.py','responses.py','routing.py','requests.py'),
}


def classes(path):
    return [n.name for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.ClassDef)]


def indexing(root,case,stage):
    copy_package(root,case)
    files = FILES[case]
    ref = f'{case}/{files[stage-1]}'
    observed = classes(root/ref)
    if stage == 1:
        signature = 'index(names)'
        objective = ('Return a sorted list of distinct public class names, preserving spelling. '
                     'Exclude names beginning with underscore. Input is a list of nonempty strings.')
        sample = "from api_index import index\nassert index(['Zoo','_B','Cat','Zoo']) == ['Cat','Zoo']\n"
    else:
        signature = 'added(before, after)'
        objective = ('Return the sorted list of distinct public class names newly added in after, '
                     'absent from before. Exclude names beginning with underscore. Both inputs are lists '
                     'of nonempty strings. Comparisons are case sensitive.')
        sample = ("from api_index import added\n"
                  "assert added(['A'],['B','B','_C','A','a'])==['B','a']\n")
    goal = ('Implement api_index.py with Python function '+signature+' for a developer API index. '+
            objective+' No mutation, imports or file I/O. Use a short implementation. '
            'Real class names in this release include '+repr(observed[:6])+'.')
    extra = ''
    for i, file in enumerate(files):
        values = classes(root/case/file)
        assert values
        # Exact source inventories plus independent duplicates, an empty delta and private names.
        for after in [values, list(reversed(values))+['_Internal']+values[:3], [], ['Only','_','Only','only']]:
            before = values[::2] if i%2 else values[1::2]
            expected = sorted({n for n in after if not n.startswith('_') and (stage==1 or n not in before)})
            extra += f'a={after!r}\nb={before!r}\n'
            extra += 'answer='+('index(a)' if stage==1 else 'added(b,a)')+'\n'
            extra += f'assert answer=={expected!r} and a=={after!r} and b=={before!r}\n'
    (root/'public.py').write_text(HEADER+sample)
    return Project(case,'swe',goal,'api_index.py','public.py'), extra
