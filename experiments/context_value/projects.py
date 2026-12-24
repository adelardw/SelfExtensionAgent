"""Reference API reconstruction. Use unmodified installed APIs only in the grader."""

from dataclasses import dataclass
from itertools import product

from click.formatting import join_options, wrap_text
from httpx import QueryParams
from starlette.datastructures import URL, URLPath


@dataclass(frozen=True)
class Case:
    package: str
    file: str
    method: str
    signature: str
    contract: str
    invoke: str
    adapter: str
    reference: object
    public: tuple
    axes: tuple
    held: tuple

    def inputs(self):
        return tuple(x for x in product(*self.axes) if x not in self.public)[:20]

    def task(self):
        return (
            self.file,
            self.method,
            self.signature,
            self.contract,
            self.invoke,
            self.adapter,
            self.public,
            self.held,
        )


def absolute(base, path, protocol, host):
    return str(URLPath(path, protocol, host).make_absolute_url(base))


def include(url, fields):
    return str(URL(url).include_query_params(**fields))


def merged(text, params):
    q = QueryParams(text)
    return [[list(pair) for pair in o.multi_items()] for o in (q.merge(params), q)]


def added(text, key, value):
    q = QueryParams(text)
    return [[list(pair) for pair in o.multi_items()] for o in (q.add(key, value), q)]


def options(items):
    return list(join_options(items))


def wrap(text, width):
    return wrap_text(text, width, preserve_paragraphs=True)


CASES = {
    "options": Case(
        "click",
        "formatting.py",
        "join_options",
        "render(options)",
        "Restore Click join_options. Given a sequence of option strings, return a tuple (formatted string, any_prefix_is_slash). Use Click option prefix conventions, sort stably by prefix length and separate options with comma-space. Probe output is a JSON list.",
        "return render(options)",
        "from click.formatting import join_options\ndef call(items): return list(join_options(items))",
        options,
        ((["--long", "-l"],), (["/a"],)),
        (
            (
                ["-b", "-a"],
                ["//server"],
                ["--a", "+x", "z"],
                ["/p", "--p", "x"],
                ["--a", "++b", "-x"],
                ["-", "--"],
                [],
            ),
        ),
        (
            (["//foo", "--b", "--a"],),
            (["abc", "-z", "+c", "_a", "//foo"],),
            (["!aa", "/long", "/b"],),
            (["++a", "/c", "--z", "A"],),
            (["-o", "/", "/q", "-z"],),
            (["-3", "=k", "x", "--"],),
        ),
    ),
    "mount": Case(
        "starlette",
        "datastructures.py",
        "make_absolute_url",
        "absolute(route,base_url)",
        "Restore Starlette URLPath.make_absolute_url. route is a URLPath, base_url is a string or URL. Build and return a URL following Starlette scheme, route host override and mount path semantics, without base query or fragment. Probe notation is base, path, route protocol, route host, output string.",
        "return absolute(self,base_url)",
        "from starlette.datastructures import URLPath\ndef call(b,p,s,h): return str(URLPath(p,s,h).make_absolute_url(b))",
        absolute,
        (
            ("https://a.test/", "/about", "", ""),
            ("http://x.test", "/live", "websocket", ""),
        ),
        (
            ("https://a.test/api/", "ws://z.test:80/v1?q=1", "wss://x.test/v2//"),
            ("/abc",),
            ("", "websocket", "http"),
            ("", "b.test"),
        ),
        (
            ("https://z.test/base///", "/x", "websocket", "w.test"),
            ("wss://q.test/a#top", "/", "http", ""),
            ("http://c.test:3000/path", "/p", "", ""),
            ("ws://d.test/m/", "/a", "http", "e.test"),
            ("https://z.test/ab?q=x", "/u/", "http", ""),
        ),
    ),
    "query": Case(
        "starlette",
        "datastructures.py",
        "include_query_params",
        "include(url,fields)",
        "Restore Starlette URL.include_query_params. Given URL object and keyword updates as dict, replace query keys following Starlette's MultiDict.update semantics, keep blanks and duplicates of untouched keys, stringify the updates, form-encode and return a new URL. Probe notation uses strings.",
        "return include(self,kwargs)",
        "from starlette.datastructures import URL\ndef call(u,fields): return str(URL(u).include_query_params(**fields))",
        include,
        (("/?a=1", {"b": 2}), ("/?q=x", {"q": "y"})),
        (
            ("/?a=1&b=2&a=3", "/p?b=&b=b&a=x#z", "?q=+&a&b="),
            ({"a": 0}, {"a": True}, {"a": None}, {"a": "x y", "z": "!"}, {}),
        ),
        (
            ("/?x=1&y=2&x=3#o", {"x": "x"}),
            ("/r?one&z=&one=1", {"a": False}),
            ("/a?a=a&c=b&d=3", {"a": "ç", "c": 3}),
            ("/?a=1&q=&%62=3", {"a": None, "b": "+"}),
            ("/path?q#q", {}),
        ),
    ),
    "merge": Case(
        "httpx",
        "_urls.py",
        "merge",
        "merge_query(query,params)",
        "Restore HTTPX QueryParams.merge. Given an existing QueryParams object and updates (dict with primitive values or lists of primitives, raw query string or None), return a new QueryParams, replacing all values of updated keys using HTTPX ordering, duplicates and primitive conversions. Preserve the original. Probe notation uses query string and returns multi_items for result and original.",
        "return merge_query(self,params)",
        "from httpx import QueryParams\ndef call(t,p):\n q=QueryParams(t)\n return [[list(pair) for pair in o.multi_items()] for o in (q.merge(p),q)]",
        merged,
        (("a=1", {"a": "x"}), ("b=1", {"a": 2})),
        (
            ("a=1&b=2&a=3", "?x=&x=7&b=2", ""),
            ({"a": ["x", "y"]}, "a=b&a=c", {"b": False}, {"a": None}, {}),
        ),
        (
            ("x=1&x=2&z=2", {"x": [1, True, None]}),
            ("a=1&b=0", "b&c=1&b=2"),
            ("k=1&b=1&b=2", None),
            ("q=3&y=7", {"q": []}),
            ("a=&a=2", {"b": [0, 1]}),
        ),
    ),
    "add": Case(
        "httpx",
        "_urls.py",
        "add",
        "append_query(query,key,value)",
        "Restore HTTPX QueryParams.add. Given a QueryParams object, a string key and primitive value, return a new QueryParams preserving previous entries, adding one more value under key using HTTPX primitive conversion and ordering. Never mutate query. Probes show original as a string, results as multi_items of result and original.",
        "return append_query(self,key,value)",
        "from httpx import QueryParams\ndef call(t,k,v):\n q=QueryParams(t)\n return [[list(pair) for pair in o.multi_items()] for o in (q.add(k,v),q)]",
        added,
        (("a=1", "a", "2"), ("b=1", "a", 3)),
        (("x=1&y=2&x=3", "a&z=2"), ("x", "a"), (None, True, False, "+", 0)),
        (
            ("a=1&b=2", "a", False),
            ("x&x=1", "x", None),
            ("", "", True),
            ("a=1&b=1&a=1", "b", "a b"),
            ("q=x", "z", 3.4),
        ),
    ),
    "wrap": Case(
        "click",
        "formatting.py",
        "wrap_text",
        "paragraphs(text,width,initial_indent,subsequent_indent,preserve_paragraphs)",
        "Restore Click wrap_text. Use Click's TextWrapper from click._textwrap, expand tabs, preserve whitespace, use visible widths. With preserve_paragraphs join lines in each paragraph with spaces and preserve its leading indentation, separate paragraphs by a blank line. A standalone backspace at paragraph start means keep subsequent lines verbatim without wrapping. Probes use empty indents and preserve_paragraphs=True.",
        "return paragraphs(text,width,initial_indent,subsequent_indent,preserve_paragraphs)",
        "from click.formatting import wrap_text\ndef call(t,w): return wrap_text(t,w,preserve_paragraphs=True)",
        wrap,
        (("hello world", 6), ("one\n\ntwo", 12)),
        (
            (
                "  hello world",
                "\n\nfoo",
                "a\nb\nc",
                "a  b",
                "\b\nabc def ghi\nj",
                "  ab\n  cd\n\n  ef",
                "\tx",
                "\na\n\n",
                "a\n\n\nb",
            ),
            (5, 12),
        ),
        (
            ("    hi there people", 11),
            ("text\n\n\n\nmore\n", 18),
            ("a\nb c", 9),
            ("a\n\n\b\nmore words than fit\nkeep", 9),
            ("  hi\n  there\n   you", 13),
            ("hi  world", 7),
        ),
    ),
}
