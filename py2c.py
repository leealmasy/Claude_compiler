#!/usr/bin/env python3
"""py2c - a Python-to-C compiler written in Python.

    python py2c.py prog.py              translate prog.py into prog.c
    python py2c.py prog.py -o out.c     choose the name of the C file
    python py2c.py prog.py --build      also compile it to a native program
    python py2c.py prog.py --run [args] behave like an interpreter: compile and run now

How it works
    1. PARSE     Python's own `ast` module turns source text into a syntax tree.
    2. DESUGAR   Complex constructs (with, lambda, comprehensions) become simpler ones.
    3. ANALYSE   Every name is classed as local, closure cell, global or built-in.
    4. GENERATE  The tree is walked and C is emitted, one statement at a time.
    5. LINK      The C runtime (values, lists, dicts, exceptions...) is put in front.

--build and --run need gcc or clang. On Windows use MinGW-w64 gcc (for example from MSYS2).
"""
import argparse
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile


class CompileError(Exception):
    def __init__(self, msg, node=None):
        self.line = getattr(node, "lineno", None)
        super().__init__(msg)


# ---------------------------------------------------------------- desugaring

class AnonFunc(ast.expr):
    """A nameless function (lambda or generator expression) with a statement body."""
    _fields = ("args", "body")
    name = "<lambda>"


class Rename(ast.NodeTransformer):
    """Rename variables, respecting lambda parameters that shadow them."""
    def __init__(self, table):
        self.table = table

    def visit_Name(self, n):
        n.id = self.table.get(n.id, n.id)
        return n

    def visit_AnonFunc(self, n):
        a = n.args
        a.defaults = [self.visit(d) for d in a.defaults]
        a.kw_defaults = [d and self.visit(d) for d in a.kw_defaults]
        own = {x.arg for x in all_params(a)}
        inner = Rename({k: v for k, v in self.table.items() if k not in own})
        n.body = [inner.visit(s) for s in n.body]
        return n


def all_params(a):
    out = a.posonlyargs + a.args + a.kwonlyargs
    return out + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else [])


class Desugar(ast.NodeTransformer):
    EAGER = {"list", "tuple", "set", "sorted", "dict"}

    def __init__(self, tree):
        self.count = 0
        self.shadowed = {n.id for n in ast.walk(tree)
                         if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.shadowed |= {n.name for n in ast.walk(tree)
                          if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    def fix(self, new, old):
        for x in ast.walk(new):
            if not hasattr(x, "lineno"):
                x.lineno = old.lineno
        return new

    def visit_Lambda(self, n):
        self.generic_visit(n)
        return self.fix(AnonFunc(args=n.args, body=[ast.Return(value=n.body)]), n)

    def isolate(self, n):
        """Comprehension variables get unique names, so they cannot leak out."""
        self.generic_visit(n)
        self.count += 1
        table = {}
        for g in n.generators:
            for x in ast.walk(g.target):
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                    table[x.id] = f"_c{self.count}_{x.id}"
        ren = Rename(table)
        for i, g in enumerate(n.generators):
            g.target = ren.visit(g.target)
            if i:
                g.iter = ren.visit(g.iter)
            g.ifs = [ren.visit(c) for c in g.ifs]
        for f in ("elt", "key", "value"):
            if hasattr(n, f):
                setattr(n, f, ren.visit(getattr(n, f)))
        n.names = sorted(table.values())
        return n

    visit_ListComp = visit_SetComp = visit_DictComp = isolate

    def visit_GeneratorExp(self, n):
        self.isolate(n)
        body = [ast.Expr(value=ast.Yield(value=n.elt))]
        first = n.generators[0].iter
        for i, g in reversed(list(enumerate(n.generators))):
            for c in reversed(g.ifs):
                body = [ast.If(test=c, body=body, orelse=[])]
            src = g.iter if i else ast.Name(id="_it", ctx=ast.Load())
            body = [ast.For(target=g.target, iter=src, body=body, orelse=[])]
        args = ast.arguments(posonlyargs=[], args=[ast.arg(arg="_it")], vararg=None,
                             kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
        fn = AnonFunc(args=args, body=body)
        fn.name = "<genexpr>"
        return self.fix(ast.Call(func=fn, args=[first], keywords=[]), n)

    def visit_Call(self, n):
        f = n.func
        eager = (isinstance(f, ast.Name) and f.id in self.EAGER - self.shadowed) or \
                (isinstance(f, ast.Attribute) and f.attr == "join")
        if eager and n.args and isinstance(n.args[0], ast.GeneratorExp):
            g = n.args[0]  # consumed completely at once: a list is equivalent and faster
            n.args[0] = ast.copy_location(ast.ListComp(elt=g.elt, generators=g.generators), g)
        return self.generic_visit(n)

    def visit_With(self, n):
        self.generic_visit(n)
        body = n.body
        for item in reversed(n.items):
            self.count += 1
            m, ok, e = (f"_w{self.count}_{x}" for x in ("mgr", "ok", "exc"))
            tree = ast.parse(
                f"{m} = 0\n{ok} = True\n0\n"
                f"try:\n try:\n  0\n except BaseException as {e}:\n  {ok} = False\n"
                f"  if not {m}.__exit__(type({e}), {e}, None): raise\n"
                f"finally:\n if {ok}: {m}.__exit__(None, None, None)").body
            for x in ast.walk(ast.Module(body=tree, type_ignores=[])):
                if hasattr(x, "lineno"):
                    x.lineno = n.lineno
            enter = ast.parse(f"{m}.__enter__()", mode="eval").body
            tree[0].value = item.context_expr
            tree[2] = ast.Assign(targets=[item.optional_vars], value=enter) \
                if item.optional_vars else ast.Expr(value=enter)
            self.fix(tree[2], n)
            for x in ast.walk(enter):
                x.lineno = n.lineno
            tree[3].body[0].body = body
            body = tree
        return body


# ------------------------------------------------------------ scope analysis

class Scope:
    def __init__(self, kind, parent, name):
        self.kind, self.parent, self.name = kind, parent, name
        self.bound, self.globals, self.nonlocals = {}, set(), set()
        self.cells, self.frees, self.params = set(), [], []
        self.is_gen = self.has_try = False
        self.deleted = set()

    def outer(self):
        s = self.parent
        while s and s.kind == "class":
            s = s.parent
        return s

    def bind(self, name, n=1):
        s = self
        if s.kind == "class" and re.match(r"_c\d+_", name):
            s = s.outer()  # comprehension variables do not become class attributes
        if name in s.globals:
            while s.parent:
                s = s.parent
            n = 2  # rebindable from elsewhere
        elif name in s.nonlocals:
            return
        s.bound[name] = s.bound.get(name, 0) + n


class Analyse(ast.NodeVisitor):
    def __init__(self, tree):
        self.module = self.scope = Scope("module", None, "<module>")
        self.of, self.uses = {}, []
        self.declare(tree.body)
        for s in tree.body:
            self.visit(s)
        for scope, name in self.uses:
            self.resolve(scope, name)

    def declare(self, body):
        """Collect global/nonlocal before anything else in the scope."""
        stack = list(body)
        while stack:
            n = stack.pop()
            if isinstance(n, ast.Global):
                self.scope.globals |= set(n.names)
            elif isinstance(n, ast.Nonlocal):
                self.scope.nonlocals |= set(n.names)
            if not isinstance(n, (ast.FunctionDef, ast.ClassDef, AnonFunc)):
                stack += ast.iter_child_nodes(n)

    def inside(self, kind, node, name, body, params=()):
        s = self.of[node] = Scope(kind, self.scope, name)
        self.scope = s
        s.params = list(params)
        for p in params:
            s.bound[p] = 1
        self.declare(body)
        for x in body:
            self.visit(x)
        self.scope = s.parent

    def visit_function(self, n):
        for d in n.args.defaults + [d for d in n.args.kw_defaults if d]:
            self.visit(d)
        for d in getattr(n, "decorator_list", []):
            self.visit(d)
        if isinstance(n, ast.FunctionDef):
            self.scope.bind(n.name)
        self.inside("function", n, n.name, n.body, [p.arg for p in all_params(n.args)])

    visit_FunctionDef = visit_AnonFunc = visit_function

    def visit_ClassDef(self, n):
        for d in n.bases + n.decorator_list:
            self.visit(d)
        self.scope.bind(n.name)
        self.inside("class", n, n.name, n.body)

    def visit_Name(self, n):
        if isinstance(n.ctx, (ast.Store, ast.Del)):
            self.scope.bind(n.id)
            if isinstance(n.ctx, ast.Del):
                self.scope.deleted.add(n.id)
        self.uses.append((self.scope, n.id))

    def visit_Import(self, n):
        for a in n.names:
            self.scope.bind(a.asname or a.name)

    def visit_ImportFrom(self, n):
        for a in n.names:
            self.scope.bind(a.asname or a.name)

    def visit_AnnAssign(self, n):
        self.visit(n.target)
        if n.value:
            self.visit(n.value)

    def visit_Try(self, n):
        s = self.scope
        while s.kind == "class":
            s = s.parent
        s.has_try = True
        for h in n.handlers:
            if h.name:
                self.scope.bind(h.name)
                self.uses.append((self.scope, h.name))
        self.generic_visit(n)

    def visit_yield(self, n):
        if self.scope.kind != "function":
            raise CompileError("'yield' outside function", n)
        self.scope.is_gen = True
        self.generic_visit(n)

    visit_Yield = visit_YieldFrom = visit_yield

    def resolve(self, scope, name):
        if scope.kind == "class":
            if name in scope.bound:
                return "class"
            scope = scope.outer()
        if scope.kind == "function" and name not in scope.globals:
            if name in scope.bound:
                return "cell" if name in scope.cells else "local"
            chain, s = [scope], scope.outer()
            while s and s.kind == "function":
                if name in s.bound:
                    s.cells.add(name)
                    for c in chain:
                        if name not in c.frees:
                            c.frees.append(name)
                    return "cell"
                chain.append(s)
                s = s.outer()
        return "global" if name in self.module.bound else "builtin"


# ---------------------------------------------------------------- generation

BINOPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div",
          ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "pow", ast.LShift: "lshift",
          ast.RShift: "rshift", ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor",
          ast.MatMult: "matmul"}
CMPOPS = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq",
          ast.NotEq: "ne", ast.Is: "is", ast.IsNot: "isnot", ast.In: "in", ast.NotIn: "notin"}
UNOPS = {ast.USub: "neg", ast.UAdd: "pos", ast.Invert: "invert"}
CONSTS = {"math": {"pi": "F(M_PI)", "e": "F(M_E)", "tau": "F(2 * M_PI)",
                   "inf": "F(INFINITY)", "nan": "F(NAN)"},
          "sys": {"argv": "sys_argv()", "stdout": "P(T_FILE, stdout)",
                  "stderr": "P(T_FILE, stderr)", "maxsize": "I(INT64_MAX)"},
          "time": {}}
IGNORED_IMPORTS = {"__future__", "typing"}


def cid(name):
    """A Python identifier as a valid C identifier."""
    return "".join(c if c.isascii() and (c.isalnum() or c == "_") else f"_u{ord(c):x}" for c in name)


def cquote(data):
    out = []
    for b in data:
        c = chr(b)
        out.append("\\" + c if c in '"\\?' else c if 32 <= b < 127 else f"\\{b:03o}")
    return '"' + "".join(out) + '"'


class Function:
    """State for the C function currently being written."""
    def __init__(self, scope):
        self.scope, self.lines, self.blocks = scope, [], []
        self.excs, self.cls = [], []


class Compiler:
    def __init__(self, source, filename="<source>"):
        self.filename = filename
        tree = ast.parse(source, filename)
        for n in ast.walk(tree):
            if isinstance(n, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
                raise CompileError("async code is not supported", n)
            if isinstance(n, ast.comprehension) and n.is_async:
                raise CompileError("async code is not supported", n.target)
        self.tree = Desugar(tree).visit(tree)
        self.names = Analyse(self.tree)
        self.runtime = RUNTIME
        self.builtins = set(re.findall(r"^\s*DEF\((\w+)\)", self.runtime, re.M)) | \
            set(re.findall(r"\bDEF\((\w+)\) \{", self.runtime))
        self.builtins |= {"math_" + m for m in re.findall(r"\bM1\((\w+), ", self.runtime)}
        self.builtins.discard("math_nm")  # the M1 macro's own parameter
        block = self.runtime.split("#define METHODS(X)")[1].split("enum {")[0]
        self.methods = set(re.findall(r"X\((\w+),", block))
        block = self.runtime.split("#define EXCS(X)")[1].split("static Value")[0]
        self.classes = set(re.findall(r"X\((\w+),", block)) | {"object"}
        self.n = 0
        self.strings, self.functions, self.protos, self.direct = {}, [], [], {}
        self.direct_nodes = {}
        self.modules = set()

    # -- small helpers

    def uid(self):
        self.n += 1
        return self.n

    def emit(self, line):
        self.f.lines.append(line)

    def temp(self, value):
        t = f"t{self.uid()}"
        self.emit(f"Value {t} = {value};")
        return t

    def string(self, s):
        if s not in self.strings:
            self.strings[s] = len(self.strings)
        return f"S[{self.strings[s]}]"

    def array(self, items):
        return "(Value[]){" + ", ".join(items) + "}" if items else "NULL"

    def fail(self, what, node):
        raise CompileError(f"{what} is not supported", node)

    # -- names

    def load(self, name):
        kind = self.names.resolve(self.f.scope, name)
        q = cquote(name.encode())
        if kind == "class":
            cls = self.f.cls[-1]
            t = self.temp(f"dget({cls}.c->d, {self.string(name)})")
            outer = self.names.resolve(self.f.scope.outer(), name) if self.f.scope.outer() else "global"
            fallback = {"local": f"chkl(v_{cid(name)}, {q})", "cell": f"chkl(*c_{cid(name)}, {q})"}.get(
                outer, f"chk(g_{cid(name)}, {q})" if name in self.names.module.bound else self.builtin(name))
            self.emit(f"if (!{t}.tag) {t} = {fallback};")
            return t
        if kind == "local":
            s = self.f.scope if self.f.scope.kind == "function" else self.f.scope.outer()
            if name in s.params and name not in s.deleted:
                return self.temp(f"v_{cid(name)}")
            return self.temp(f"chkl(v_{cid(name)}, {q})")
        if kind == "cell":
            return self.temp(f"chkl(*c_{cid(name)}, {q})")
        if kind == "global":
            if name in self.builtins | self.classes:  # e.g. redefined later on
                t = self.temp(f"g_{cid(name)}")
                self.emit(f"if (!{t}.tag) {t} = {self.builtin(name)};")
                return t
            return self.temp(f"chk(g_{cid(name)}, {q})")
        return self.builtin(name)

    def builtin(self, name):
        if name in self.classes:
            return f"E_{name}"
        if name in self.builtins and "_" not in name:
            return f"BV({name})"
        if name == "__name__":
            return self.string("__main__")
        if name == "NotImplemented":
            return "P(T_NOTIMPL, NULL)"
        return f"nameerr({cquote(name.encode())}, 0)"

    def is_builtin(self, node, name=None):
        return isinstance(node, ast.Name) and (name is None or node.id == name) and \
            node.id in self.builtins and "_" not in node.id and \
            self.names.resolve(self.f.scope, node.id) == "builtin"

    def store(self, name, value):
        kind = self.names.resolve(self.f.scope, name)
        if kind == "class":
            self.emit(f"cls_set({self.f.cls[-1]}, {self.string(name)}, {value});")
        else:
            var = {"local": "v_", "cell": "*c_", "global": "g_"}[kind] + cid(name)
            self.emit(f"{var} = {value};")

    # -- expressions: emit the work, return a C expression that is free of side effects

    def expr(self, n):
        m = getattr(self, "e_" + type(n).__name__, None)
        if not m:
            self.fail(type(n).__name__, n)
        return m(n)

    def cond(self, n):
        return f"truthy({self.expr(n)})"

    def e_Constant(self, n):
        v = n.value
        if v is None:
            return "NONE"
        if v is NotImplemented:
            return "P(T_NOTIMPL, NULL)"
        if isinstance(v, bool):
            return f"B({int(v)})"
        if isinstance(v, int):
            if v >= 2 ** 63:
                raise CompileError(f"integer {v} does not fit in 64 bits", n)
            return f"I({v}LL)"
        if isinstance(v, float):
            return "F(INFINITY)" if v == float("inf") else f"F({v!r})"
        if isinstance(v, str):
            return self.string(v)
        self.fail(f"a {type(v).__name__} literal", n)

    def e_Name(self, n):
        return self.load(n.id)

    def e_NamedExpr(self, n):
        v = self.expr(n.value)
        self.store(n.target.id, v)
        return v

    def e_BinOp(self, n):
        a, b = self.expr(n.left), self.expr(n.right)
        return self.temp(f"op_{BINOPS[type(n.op)]}({a}, {b})")

    def e_UnaryOp(self, n):
        if isinstance(n.op, ast.Not):
            return self.temp(f"B(!{self.cond(n.operand)})")
        return self.temp(f"op_{UNOPS[type(n.op)]}({self.expr(n.operand)})")

    def e_BoolOp(self, n):
        t = self.temp(self.expr(n.values[0]))
        for v in n.values[1:]:
            self.emit(f"if ({'' if isinstance(n.op, ast.And) else '!'}truthy({t})) {{")
            self.emit(f"{t} = {self.expr(v)};")
        self.emit("}" * (len(n.values) - 1))
        return t

    def e_Compare(self, n):
        a = self.expr(n.left)
        b = self.expr(n.comparators[0])
        t = self.temp(f"op_{CMPOPS[type(n.ops[0])]}({a}, {b})")
        for op, right in zip(n.ops[1:], n.comparators[1:]):
            a = b
            self.emit(f"if (truthy({t})) {{")
            b = self.expr(right)
            self.emit(f"{t} = op_{CMPOPS[type(op)]}({a}, {b});")
        self.emit("}" * (len(n.ops) - 1))
        return t

    def e_IfExp(self, n):
        c = self.cond(n.test)
        t = f"t{self.uid()}"
        self.emit(f"Value {t}; if ({c}) {{")
        self.emit(f"{t} = {self.expr(n.body)};")
        self.emit("} else {")
        self.emit(f"{t} = {self.expr(n.orelse)};")
        self.emit("}")
        return t

    def sequence(self, elts):
        """Build a List* from elements that may include *starred ones."""
        l = f"l{self.uid()}"
        self.emit(f"List *{l} = newlist({len(elts)});")
        for e in elts:
            if isinstance(e, ast.Starred):
                self.emit(f"extend({l}, {self.expr(e.value)});")
            else:
                self.emit(f"push({l}, {self.expr(e)});")
        return l

    def e_List(self, n, kind="list"):
        if any(isinstance(e, ast.Starred) for e in n.elts):
            return self.temp(f"P(T_{kind.upper()}, {self.sequence(n.elts)})")
        items = [self.expr(e) for e in n.elts]
        return self.temp(f"{kind}({len(items)}, {self.array(items)})")

    def e_Tuple(self, n):
        return self.e_List(n, "tuple")

    def e_Set(self, n):
        l = self.sequence(n.elts)
        return self.temp(f"b_set(1, (Value[]){{P(T_LIST, {l})}}, NULL)")

    def e_Dict(self, n):
        d = f"d{self.uid()}"
        self.emit(f"Dict *{d} = newdict();")
        for k, v in zip(n.keys, n.values):
            if k is None:
                self.emit(f"dupdate({d}, {self.expr(v)});")
            else:
                k = self.expr(k)
                self.emit(f"dset({d}, {k}, {self.expr(v)});")
        return f"P(T_DICT, {d})"

    def comprehension(self, n, start, add):
        out = self.uid()
        self.emit(start.format(out))
        for name in n.names:  # a fresh cell each time the comprehension runs
            if self.names.resolve(self.f.scope, name) == "cell":
                self.emit(f"c_{cid(name)} = newcell(UNBOUND);")

        def level(i):
            if i == len(n.generators):
                add(out)
                return
            g = n.generators[i]

            def body():
                for c in g.ifs:
                    self.emit(f"if ({self.cond(c)}) {{")
                level(i + 1)
                self.emit("}" * len(g.ifs))
            self.loop(g.target, g.iter, body, [])
        level(0)
        return out

    def e_ListComp(self, n):
        i = self.comprehension(n, "List *l{} = newlist(0);",
                               lambda o: self.emit(f"push(l{o}, {self.expr(n.elt)});"))
        return f"P(T_LIST, l{i})"

    def e_SetComp(self, n):
        i = self.comprehension(n, "Dict *d{} = newdict();",
                               lambda o: self.emit(f"dset(d{o}, {self.expr(n.elt)}, NONE);"))
        return f"P(T_SET, d{i})"

    def e_DictComp(self, n):
        def add(o):
            k = self.expr(n.key)
            self.emit(f"dset(d{o}, {k}, {self.expr(n.value)});")
        return f"P(T_DICT, d{self.comprehension(n, 'Dict *d{} = newdict();', add)})"

    def e_JoinedStr(self, n):
        parts = []
        for v in n.values:
            if isinstance(v, ast.Constant):
                parts.append(self.string(v.value))
                continue
            x = self.expr(v.value)
            if v.conversion in (114, 97):
                x = self.temp(f"repr_({x})")
            elif v.conversion == 115:
                x = self.temp(f"str_({x})")
            if v.format_spec:
                x = self.temp(f"format_({x}, {self.expr(v.format_spec)})")
            else:
                x = self.temp(f"str_({x})")
            parts.append(x)
        return self.temp(f"joinn({len(parts)}, {self.array(parts)})") if parts else self.string("")

    def e_Attribute(self, n):
        return self.temp(f"getattr_({self.expr(n.value)}, {self.string(n.attr)})")

    def slice(self, s):
        return ", ".join(self.expr(x) if x else "NONE" for x in (s.lower, s.upper, s.step))

    def e_Subscript(self, n):
        o = self.expr(n.value)
        if isinstance(n.slice, ast.Slice):
            return self.temp(f"getslice({o}, {self.slice(n.slice)})")
        return self.temp(f"getitem({o}, {self.expr(n.slice)})")

    def e_Slice(self, n):
        self.fail("a slice inside a tuple index", n)

    def e_Yield(self, n):
        return self.temp(f"yield_({self.expr(n.value) if n.value else 'NONE'})")

    def e_YieldFrom(self, n):
        return self.temp(f"yield_from({self.expr(n.value)})")

    def e_AnonFunc(self, n):
        return self.function(n)

    def e_Call(self, n):
        f, line = n.func, getattr(n, "lineno", 0)
        star = any(isinstance(a, ast.Starred) for a in n.args)
        if isinstance(f, ast.Name) and f.id == "super" and self.names.resolve(self.f.scope, "super") == "builtin":
            s = self.f.scope
            if n.args or s.kind != "function" or not s.params:
                self.fail("super() with arguments or outside a method", n)
            return self.temp(f"mk_super(self->owner, {self.load(s.params[0])})")
        method = isinstance(f, ast.Attribute) and not star
        if method:
            target = self.expr(f.value)
        elif not self.is_builtin(f):
            target = self.expr(f)
        if star:
            l = self.sequence(n.args)
            argc, args = f"{l}->n", f"{l}->a"
        else:
            items = [self.expr(a) for a in n.args]
            argc, args = len(items), self.array(([target] if method else []) + items)
        kw = "NULL"
        if n.keywords:
            kw = f"k{self.uid()}"
            self.emit(f"Dict *{kw} = newdict();")
            for k in n.keywords:
                v = self.expr(k.value)
                self.emit(f"dset({kw}, {self.string(k.arg)}, {v});" if k.arg else f"dupdate({kw}, {v});")
        if method:
            mid = f"M_{f.attr}" if f.attr in self.methods else "0"
            r = self.temp(f"callm({self.string(f.attr)}, {mid}, {argc}, {args}, {kw})")
        elif self.is_builtin(f):
            return self.temp(f"b_{f.id}({argc}, {args}, {kw})")
        elif isinstance(f, ast.Name) and self.direct.get(f.id, (None, -1))[1] == argc and kw == "NULL" and not star \
                and self.names.resolve(self.f.scope, f.id) == "global":
            r = self.temp(f"{self.direct[f.id][0]}({target}.fn, {args})")
        else:
            r = self.temp(f"call({target}, {argc}, {args}, {kw})")
        self.emit(f"LN = {line};")  # the callee moved the line marker
        return r

    # -- functions

    def function(self, n):
        """Compile a function body and return an expression creating the closure."""
        scope, a = self.names.of[n], n.args
        num = self.uid()
        cname = f"f{num}_{cid(n.name)}"
        if n in self.direct_nodes:
            cname = self.direct_nodes[n]
        pos, kwo = a.posonlyargs + a.args, a.kwonlyargs
        slots = pos + kwo + [x for x in (a.vararg, a.kwarg) if x]
        # default values are evaluated now, in the enclosing function
        defaults = "NULL"
        given = [None] * (len(pos) - len(a.defaults)) + a.defaults + a.kw_defaults
        if any(given):
            vals = [self.expr(d) if d else "UNBOUND" for d in given]
            defaults = f"q{num}"
            self.emit(f"Value *{defaults} = xalloc({len(vals)} * sizeof(Value));")
            for i, v in enumerate(vals):
                self.emit(f"{defaults}[{i}] = {v};")
        cells = "NULL"
        if scope.frees:
            cells = f"e{num}"
            self.emit(f"Value **{cells} = xalloc({len(scope.frees)} * sizeof(Value *));")
            for i, name in enumerate(scope.frees):
                self.emit(f"{cells}[{i}] = c_{cid(name)};")
        params = ", ".join(cquote(x.arg.encode()) for x in pos + kwo) or "0"
        self.protos.append(f"static Value {cname}(Fn *self, Value *args);")
        self.protos.append(f"static const char *p{num}[] = {{{params}}};")
        self.protos.append(f"static const FnDef d{num} = {{{cquote(n.name.encode())}, {cname}, {len(pos)}, {len(kwo)}, "
                           f"{int(bool(a.vararg))}, {int(bool(a.kwarg))}, {int(scope.is_gen)}, p{num}}};")

        saved, self.f = getattr(self, "f", None), Function(scope)
        # setjmp only preserves changed variables that are volatile
        vol = "volatile " if scope.has_try else ""
        self.emit("STACKCHK;")
        for i, x in enumerate(slots):
            if x.arg in scope.cells:
                self.emit(f"Value *{vol}c_{cid(x.arg)} = newcell(args[{i}]);")
            else:
                self.emit(f"{vol}Value v_{cid(x.arg)} = args[{i}];")
        for name in scope.bound:
            if name in scope.params:
                continue
            if name in scope.cells:
                self.emit(f"Value *{vol}c_{cid(name)} = newcell(UNBOUND);")
            else:
                self.emit(f"{vol}Value v_{cid(name)} = UNBOUND;")
        for i, name in enumerate(scope.frees):
            self.emit(f"Value *{vol}c_{cid(name)} = self->cells[{i}];")
        if scope.has_try:
            self.emit("volatile Value rv = NONE;")
        self.body(n.body)
        self.emit("return NONE;")
        self.functions.append(f"/* {n.name}, line {n.lineno} */\nstatic Value {cname}(Fn *self, Value *args) {{\n"
                              + self.layout(self.f.lines, 1) + "\n}\n")
        self.f = saved
        owner = "self->owner" if saved.scope.kind == "function" else "NULL"
        if saved.scope.kind == "class":
            owner = f"{saved.cls[-1]}.c"
        return self.temp(f"mkfn(&d{num}, {cells}, {defaults}, {owner})")

    @staticmethod
    def layout(lines, depth):
        out = []
        for l in lines:
            if not l:
                continue
            lead = len(l) - len(l.lstrip("}"))
            pre = "  " * max(depth - lead, 0)
            out.append(pre + l)
            depth += l.count("{") - l.count("}")
        return "\n".join(out)

    # -- statements

    def body(self, stmts):
        for s in stmts:
            m = getattr(self, "s_" + type(s).__name__, None)
            if not m:
                self.fail(type(s).__name__, s)
            if not isinstance(s, (ast.Pass, ast.Global, ast.Nonlocal)):
                self.emit(f"LN = {s.lineno};")
            m(s)

    def s_Pass(self, n):
        pass

    s_Global = s_Nonlocal = s_Pass

    def s_Expr(self, n):
        if not isinstance(n.value, ast.Constant):
            self.expr(n.value)

    def s_Assign(self, n):
        t = n.targets[0]
        if len(n.targets) == 1 and isinstance(t, (ast.Tuple, ast.List)) and isinstance(n.value, (ast.Tuple, ast.List)) \
                and len(t.elts) == len(n.value.elts) \
                and not any(isinstance(e, ast.Starred) for e in t.elts + n.value.elts):
            for target, v in zip(t.elts, [self.expr(e) for e in n.value.elts]):
                self.assign(target, v)  # a, b = b, a without building a tuple
            return
        v = self.expr(n.value)
        for t in n.targets:
            self.assign(t, v)

    def s_AnnAssign(self, n):
        if n.value:
            self.assign(n.target, self.expr(n.value))

    def assign(self, t, v):
        if isinstance(t, ast.Name):
            self.store(t.id, v)
        elif isinstance(t, ast.Attribute):
            self.emit(f"setattr_({self.expr(t.value)}, {self.string(t.attr)}, {v});")
        elif isinstance(t, ast.Subscript):
            o = self.expr(t.value)
            if isinstance(t.slice, ast.Slice):
                self.emit(f"setslice({o}, {self.slice(t.slice)}, {v});")
            else:
                self.emit(f"setitem({o}, {self.expr(t.slice)}, {v});")
        elif isinstance(t, (ast.Tuple, ast.List)):
            u, k = f"u{self.uid()}", len(t.elts)
            stars = [i for i, e in enumerate(t.elts) if isinstance(e, ast.Starred)]
            self.emit(f"Value {u}[{k + 1}];")
            if stars:
                self.emit(f"unpack_star({v}, {stars[0]}, {k - stars[0] - 1}, {u});")
            else:
                self.emit(f"unpack({v}, {k}, {u});")
            self.spread(t, u)
        else:
            self.fail(f"assignment to {type(t).__name__}", t)

    def spread(self, t, u):
        for i, e in enumerate(t.elts):
            self.assign(e.value if isinstance(e, ast.Starred) else e, f"{u}[{i}]")

    def s_AugAssign(self, n):
        op, t = BINOPS[type(n.op)], n.target

        def apply(cur):
            cur = self.temp(cur)
            v = self.expr(n.value)
            return self.temp(f"AUG({op.upper()}, op_{op}, {cur}, {v})")
        if isinstance(t, ast.Name):
            self.store(t.id, apply(self.load(t.id)))
        elif isinstance(t, ast.Attribute):
            o = self.expr(t.value)
            r = apply(f"getattr_({o}, {self.string(t.attr)})")
            self.emit(f"setattr_({o}, {self.string(t.attr)}, {r});")
        elif isinstance(t.slice, ast.Slice):
            self.fail("augmented assignment to a slice", n)
        else:
            o, k = self.expr(t.value), self.expr(t.slice)
            r = apply(f"getitem({o}, {k})")
            self.emit(f"setitem({o}, {k}, {r});")

    def s_Delete(self, n):
        for t in n.targets:
            if isinstance(t, ast.Name):
                self.load(t.id)
                self.store(t.id, "UNBOUND")
            elif isinstance(t, ast.Attribute):
                self.emit(f"delattr_({self.expr(t.value)}, {self.string(t.attr)});")
            elif isinstance(t, ast.Subscript):
                o = self.expr(t.value)
                if isinstance(t.slice, ast.Slice):
                    self.emit(f"delslice({o}, {self.slice(t.slice)});")
                else:
                    self.emit(f"delitem({o}, {self.expr(t.slice)});")
            else:
                self.fail("this form of del", n)

    def s_If(self, n):
        self.emit(f"if ({self.cond(n.test)}) {{")
        self.body(n.body)
        if n.orelse:
            self.emit("} else {")
            self.body(n.orelse)
        self.emit("}")

    def s_While(self, n):
        i = self.uid()
        self.emit("for (;;) {")
        self.emit(f"if (!{self.cond(n.test)}) break;")
        self.f.blocks.append(("loop", i))
        self.body(n.body)
        self.f.blocks.pop()
        self.emit(f"next{i}:;")
        self.emit("}")
        self.body(n.orelse)
        self.emit(f"done{i}:;")

    def s_For(self, n):
        self.loop(n.target, n.iter, lambda: self.body(n.body), n.orelse)

    def loop(self, target, source, body, orelse):
        i = self.uid()
        self.emit("{")
        if isinstance(source, ast.Call) and self.is_builtin(source.func, "range") and not source.keywords \
                and 1 <= len(source.args) <= 3 and not any(isinstance(a, ast.Starred) for a in source.args):
            a = [self.expr(x) for x in source.args]  # plain counting loop, no iterator object
            r = self.temp(f"b_range({len(a)}, {self.array(a)}, NULL)")
            self.emit(f"int64_t i{i}, n{i} = {r}.r->n, a{i} = {r}.r->start, s{i} = {r}.r->step;")
            self.emit(f"for (i{i} = 0; i{i} < n{i}; i{i}++) {{")
            self.assign(target, f"I(a{i} + i{i} * s{i})")
        else:
            self.emit(f"Iter *i{i} = iter_({self.expr(source)}).it;")
            self.emit("for (;;) {")
            if isinstance(target, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in target.elts):
                k = len(target.elts)
                self.emit(f"Value x{i}[{k + 1}]; if (!iternext_unpack(i{i}, {k}, x{i})) break;")
                self.spread(target, f"x{i}")
            else:
                self.emit(f"Value x{i}; if (!iternext(i{i}, &x{i})) break;")
                self.assign(target, f"x{i}")
        self.f.blocks.append(("loop", i))
        body()
        self.f.blocks.pop()
        self.emit(f"next{i}:;")
        self.emit("}")
        self.body(orelse)
        self.emit("}")
        self.emit(f"done{i}:;")

    def jump(self, kind):
        """Leave the current block: undo exception handlers, run finally blocks."""
        for b in reversed(self.f.blocks):
            if b[0] == "loop" and kind != "return":
                self.emit(f"goto {'done' if kind == 'break' else 'next'}{b[1]};")
                return
            if b[0] in ("try", "finally"):
                self.emit(f"H = h{b[1]}.prev;")
            if b[0] == "finally":
                b[2].add(kind)
                code = {"return": 2, "break": 3, "continue": 4}[kind]
                self.emit(f"w{b[1]} = {code}; goto fin{b[1]};")
                return
        self.emit("return rv;")

    def s_Break(self, n):
        self.jump("break")

    def s_Continue(self, n):
        self.jump("continue")

    def s_Return(self, n):
        v = self.expr(n.value) if n.value else "NONE"
        if any(b[0] in ("try", "finally") for b in self.f.blocks):
            self.emit(f"rv = {v};")
            self.jump("return")
        else:
            self.emit(f"return {v};")

    def s_Try(self, n):
        if n.finalbody:
            i, used = self.uid(), set()
            self.emit(f"{{ Handler h{i}; volatile int w{i} = 0; volatile Value x{i} = NONE; h{i}.prev = H; H = &h{i};")
            self.emit(f"if (!CATCH(h{i}.jb)) {{")
            self.f.blocks.append(("finally", i, used))
            if n.handlers:
                self.handlers(n)
            else:
                self.body(n.body)
            self.f.blocks.pop()
            self.emit(f"H = h{i}.prev;")
            self.emit(f"}} else {{ w{i} = 1; x{i} = EXC; }}")
            self.emit(f"fin{i}:;")
            self.body(n.finalbody)
            self.emit(f"if (w{i} == 1) raise_(x{i});")
            for kind, code in (("return", 2), ("break", 3), ("continue", 4)):
                if kind in used:
                    self.emit(f"if (w{i} == {code}) {{")
                    self.jump(kind)
                    self.emit("}")
            self.emit("}")
        else:
            self.handlers(n)

    def handlers(self, n):
        i = self.uid()
        self.emit(f"{{ Handler h{i}; h{i}.prev = H; H = &h{i};")
        self.emit(f"if (!CATCH(h{i}.jb)) {{")
        self.f.blocks.append(("try", i))
        self.body(n.body)
        self.f.blocks.pop()
        self.emit(f"H = h{i}.prev;")
        self.body(n.orelse)
        self.emit("} else {")
        self.emit(f"Value e{i} = EXC;")
        self.f.excs.append(f"e{i}")
        depth = 0
        for h in n.handlers:
            if h.type:
                self.emit(f"if (exc_match(e{i}, {self.expr(h.type)})) {{")
            else:
                self.emit("{")
            if h.name:
                self.store(h.name, f"e{i}")
            self.body(h.body)
            if h.name:
                self.store(h.name, "UNBOUND")
            self.emit("} else {" if h.type else "}")
            depth += bool(h.type)
        if all(h.type for h in n.handlers):
            self.emit(f"raise_(e{i});")
        self.emit("}" * depth)
        self.f.excs.pop()
        self.emit("}")
        self.emit("}")

    def s_Raise(self, n):
        if n.exc:
            v = self.expr(n.exc)
            if n.cause:
                self.expr(n.cause)
            self.emit(f"raise_({v});")
        elif self.f.excs:
            self.emit(f"raise_({self.f.excs[-1]});")
        else:
            self.emit('throw_(E_RuntimeError, "No active exception to reraise");')

    def s_Assert(self, n):
        self.emit(f"if (!{self.cond(n.test)}) {{")
        if n.msg:
            self.emit(f"throwv(E_AssertionError, {self.expr(n.msg)});")
        else:
            self.emit("raise_(E_AssertionError);")
        self.emit("}")

    def decorate(self, n, v, decorators):
        for d in reversed(decorators):
            v = self.temp(f"call({d}, 1, {self.array([v])}, NULL)")
        self.store(n.name, v)

    def s_FunctionDef(self, n):
        ds = [self.expr(d) for d in n.decorator_list]
        self.decorate(n, self.function(n), ds)

    def s_ClassDef(self, n):
        if n.keywords:
            self.fail("a metaclass or class keyword", n)
        ds = [self.expr(d) for d in n.decorator_list]
        bases = [self.expr(b) for b in n.bases] or ["E_object"]
        k = self.temp(f"mkclass({cquote(n.name.encode())}, {len(bases)}, {self.array(bases)})")
        outer, self.f.scope = self.f.scope, self.names.of[n]
        self.f.cls.append(k)
        self.body(n.body)
        self.f.cls.pop()
        self.f.scope = outer
        self.decorate(n, k, ds)

    def module_ref(self, name, node):
        if name not in CONSTS:
            raise CompileError(f"module '{name}' is not available (supported: {', '.join(sorted(CONSTS))})", node)
        self.modules.add(name)
        return f"M_{name}_"

    def s_Import(self, n):
        for a in n.names:
            if a.name not in IGNORED_IMPORTS:
                self.store(a.asname or a.name, self.module_ref(a.name, n))

    def s_ImportFrom(self, n):
        if n.module in IGNORED_IMPORTS:
            return
        for a in n.names:
            m = self.module_ref(n.module, n)
            if a.name not in CONSTS[n.module] and f"{n.module}_{a.name}" not in self.builtins:
                raise CompileError(f"'{n.module}.{a.name}' is not available", n)
            self.store(a.asname or a.name, self.temp(f"getattr_({m}, {self.string(a.name)})"))

    # -- whole program

    def compile(self):
        mod = self.names.module
        for s in self.tree.body:  # functions that are never rebound can be called directly
            if isinstance(s, ast.FunctionDef) and mod.bound.get(s.name) == 1 and not s.decorator_list:
                a = s.args
                if not (a.vararg or a.kwarg or a.kwonlyargs or self.names.of[s].is_gen):
                    self.direct[s.name] = (f"fn_{cid(s.name)}", len(a.posonlyargs + a.args))
                    self.direct_nodes[s] = self.direct[s.name][0]
        self.f = Function(mod)
        self.body(self.tree.body)
        main = self.f.lines
        init = []
        for m in sorted(self.modules):
            init.append(f"M_{m}_ = mkmodule();")
            entries = {b[len(m) + 1:]: f"BV({b})" for b in sorted(self.builtins) if b.startswith(m + "_")}
            entries.update(CONSTS[m])
            for k, v in entries.items():
                init.append(f"dset(M_{m}_.pr->a.d, {self.string(k)}, {v});")
        for s, i in self.strings.items():
            data = s.encode("utf-8", "surrogatepass")
            init.insert(0, f"S[{i}] = intern({cquote(data)}, {len(data)});")
        return "\n".join(
            [f"/* Generated by py2c from {os.path.basename(self.filename)} */", self.runtime,
             f"static Value S[{len(self.strings) + 1}];"]
            + [f"static Value g_{cid(g)};" for g in mod.bound]
            + [f"static Value M_{m}_;" for m in sorted(self.modules)]
            + self.protos + [""] + self.functions
            + ["int main(int argc, char **argv) {", f"  SRCNAME = {cquote(self.filename.encode())};",
               "  rt_init(argc, argv);", "  Fn *self = NULL;", self.layout(init, 1), self.layout(main, 1),
               "  fflush(stdout);", "  return 0;", "}", ""])


def compile_source(source, filename="<source>"):
    """Translate Python source text and return C source text."""
    return Compiler(source, filename).compile()


def build(c_file, exe):
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        sys.exit("py2c: no C compiler found; install gcc or clang")
    cmd = [cc, "-O2", "-w", "-std=gnu11", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
           c_file, "-o", exe, "-lm"]
    if os.name == "nt":
        cmd.append("-Wl,--stack,67108864")  # deep recursion, as on Linux
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"py2c: the C compiler failed (this is a py2c bug)\n{r.stderr[:3000]}")


def main():
    p = argparse.ArgumentParser(description="Compile Python to C.")
    p.add_argument("source", help="the Python file")
    p.add_argument("-o", "--output", help="output file")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("-b", "--build", action="store_true", help="also build a native program")
    mode.add_argument("-r", "--run", nargs=argparse.REMAINDER, metavar="ARG",
                      help="compile and run at once; everything after this goes to the program")
    a = p.parse_args()
    try:
        with open(a.source, encoding="utf-8") as f:
            code = compile_source(f.read(), a.source)
    except OSError as e:
        sys.exit(f"py2c: {e}")
    except SyntaxError as e:
        sys.exit(f"{a.source}:{e.lineno}: syntax error: {e.msg}")
    except CompileError as e:
        sys.exit(f"{a.source}:{e.line or '?'}: error: {e}")
    stem = os.path.splitext(a.source)[0]
    if a.run is not None:
        with tempfile.TemporaryDirectory() as d:
            c, exe = os.path.join(d, "prog.c"), os.path.join(d, "prog.exe")
            with open(c, "w", encoding="utf-8") as f:
                f.write(code)
            build(c, exe)
            sys.exit(subprocess.run([exe] + a.run).returncode)
    c = stem + ".c" if a.build or not a.output else a.output
    with open(c, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"wrote {c}")
    if a.build:
        exe = a.output or stem + (".exe" if os.name == "nt" else "")
        if os.path.abspath(exe) == os.path.abspath(a.source):
            exe += ".out"
        build(c, exe)
        print(f"built {exe}")


# ------------------------------------------------------------- the C runtime

RUNTIME = r'''
/* ===== py2c runtime: dynamically typed Python values in C ===== */
#undef _FORTIFY_SOURCE
#define _GNU_SOURCE
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#ifdef _WIN32
#define __USE_MINGW_ANSI_STDIO 1
#define _USE_MATH_DEFINES
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#endif
#include <ctype.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
/* a NULL frame makes longjmp a plain jump, without Windows stack unwinding */
#define CATCH(jb) _setjmp(jb, NULL)
#define JUMP(jb) longjmp(jb, 1)
static void *memmem(const void *h, size_t hn, const void *n, size_t nn) {
  const char *p = h, *e = p + hn;
  while ((size_t)(e - p) >= nn && (p = memchr(p, *(const char *)n, (e - p) - nn + 1))) { if (!memcmp(p, n, nn)) return (void *)p; p++; }
  return NULL;
}
static double now(int wall) {
  if (wall) { FILETIME f; GetSystemTimePreciseAsFileTime(&f); return (((uint64_t)f.dwHighDateTime << 32 | f.dwLowDateTime) - 116444736000000000ull) / 1e7; }
  LARGE_INTEGER c, q; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&q); return (double)c.QuadPart / q.QuadPart;
}
static void nap(double d) { Sleep((DWORD)(d * 1000)); }
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <ucontext.h>
#define CATCH(jb) _setjmp(jb)
#define JUMP(jb) _longjmp(jb, 1)
static double now(int wall) { struct timespec t; clock_gettime(wall ? CLOCK_REALTIME : CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void nap(double d) { struct timespec t = {(time_t)d, (long)((d - floor(d)) * 1e9)}; nanosleep(&t, NULL); }
#endif

typedef enum { T_UNBOUND, T_NONE, T_BOOL, T_INT, T_FLOAT, T_STR, T_LIST, T_TUPLE, T_DICT, T_SET,
  T_RANGE, T_FN, T_BUILTIN, T_BOUND, T_CLASS, T_OBJ, T_ITER, T_SUPER, T_PROP, T_STATIC, T_CLSM,
  T_MODULE, T_FILE, T_NOTIMPL } Tag;
typedef struct Str Str; typedef struct List List; typedef struct Dict Dict; typedef struct Fn Fn;
typedef struct Class Class; typedef struct Obj Obj; typedef struct Iter Iter; typedef struct Gen Gen;
typedef struct Builtin Builtin; typedef struct Pair Pair; typedef struct Range Range;
typedef struct Value { int tag; union { int64_t i; double f; void *p; Str *s; List *l; Dict *d; Fn *fn;
  Class *c; Obj *o; Iter *it; Builtin *b; Pair *pr; Range *r; }; } Value;
typedef struct { int64_t cap, used; char data[]; } Buf;
struct Str { int64_t n, cp; uint64_t h; char *s; Buf *b; };       /* bytes, code points, hash */
struct List { int64_t n, cap; Value *a; };                         /* also used for tuples */
typedef struct { Value k, v; uint64_t h; } Ent;
struct Dict { int64_t n, used, cap, isz; int32_t *idx; Ent *e; };  /* insertion ordered; also sets */
struct Range { int64_t start, stop, step, n; };
struct Pair { Value a, b; int mid; };                              /* bound methods, super, property */
typedef struct { const char *name; Value (*code)(Fn *, Value *); int npos, nkwo, var, kw, gen; const char **params; } FnDef;
struct Fn { const FnDef *def; Value **cells; Value *defaults; Class *owner; };
struct Builtin { const char *name; Value (*f)(int, Value *, Dict *); int tag, method; };
struct Class { const char *name; int nmro, isexc, hasprop; Class **mro; Dict *d; List *bases; };
struct Obj { Class *c; Dict *d; int line; };
typedef struct Handler { jmp_buf jb; struct Handler *prev; } Handler;

#define I(x) ((Value){T_INT, {.i = (x)}})
#define F(x) ((Value){T_FLOAT, {.f = (x)}})
#define B(x) ((Value){T_BOOL, {.i = (x) ? 1 : 0}})
#define P(t, x) ((Value){(t), {.p = (x)}})
#define NONE ((Value){T_NONE, {0}})
#define UNBOUND ((Value){T_UNBOUND, {0}})
#define BV(name) P(T_BUILTIN, &o_##name)
#define LIKELY(x) __builtin_expect(!!(x), 1)

static Handler *H; static Value EXC; static int LN; static char *SLIM; static Gen *CURG;
static const char *SRCNAME = "<source>";
static int ARGC; static char **ARGV;

/* names the runtime itself needs, interned at start-up */
#define NAMES(X) X(__init__) X(__str__) X(__repr__) X(__eq__) X(__ne__) X(__lt__) X(__le__) X(__gt__) X(__ge__) \
  X(__hash__) X(__len__) X(__bool__) X(__getitem__) X(__setitem__) X(__delitem__) X(__contains__) X(__iter__) \
  X(__next__) X(__call__) X(__getattr__) X(__neg__) X(__pos__) X(__invert__) X(__abs__) X(__name__) X(__class__) \
  X(__dict__) X(__doc__) X(args) X(key) X(reverse) X(sep) X(end) X(file) X(flush) X(setter) X(value) X(start) X(default) \
  X(__int__) X(__float__) X(strict) X(maxsplit) X(__reversed__)
#define X(n) static Value N_##n;
NAMES(X)
#undef X

/* exception hierarchy */
#define EXCS(X) X(BaseException, object) X(Exception, BaseException) X(SystemExit, BaseException) \
  X(KeyboardInterrupt, BaseException) X(ArithmeticError, Exception) X(ZeroDivisionError, ArithmeticError) \
  X(OverflowError, ArithmeticError) X(LookupError, Exception) X(IndexError, LookupError) X(KeyError, LookupError) \
  X(ValueError, Exception) X(TypeError, Exception) X(NameError, Exception) X(UnboundLocalError, NameError) \
  X(AttributeError, Exception) X(RuntimeError, Exception) X(RecursionError, RuntimeError) \
  X(NotImplementedError, RuntimeError) X(StopIteration, Exception) X(AssertionError, Exception) \
  X(OSError, Exception) X(EOFError, Exception) X(MemoryError, Exception)
static Value E_object;
#define X(n, b) static Value E_##n;
EXCS(X)
#undef X

static void raise_(Value e) __attribute__((noreturn));
static void throw_(Value cls, const char *fmt, ...) __attribute__((noreturn, cold));
static Value call(Value f, int n, Value *a, Dict *kw);
static Value getattr_(Value o, Value name);
static Value find_attr(Value o, Value name);
static Value str_(Value v); static Value repr_(Value v);
static int eq(Value a, Value b); static Value rich(int op, Value a, Value b);
static int truthy_slow(Value v); static const char *tname(Value v);
static Value iter_(Value v); static int iternext(Iter *it, Value *out);
static Value format_(Value v, Value spec);

/* ---------- memory: bump allocator, released when the program exits ---------- */
static char *bump, *bump_end;
static void *oom(void *p) { if (!p) { fprintf(stderr, "MemoryError\n"); exit(1); } return p; }
static inline void *xalloc(size_t n) {
  n = (n + 15) & ~(size_t)15;
  if (n > 32768) return oom(calloc(1, n));
  if (!bump || bump + n > bump_end) { bump = oom(calloc(1, 1 << 20)); bump_end = bump + (1 << 20); }
  void *p = bump; bump += n; return p;
}
#define NEW(T) ((T *)xalloc(sizeof(T)))
static Value *newcell(Value v) { Value *c = NEW(Value); *c = v; return c; }
#define STACKCHK do { if (__builtin_expect((char *)__builtin_frame_address(0) < SLIM, 0)) stack_overflow(); } while (0)
static void stack_overflow(void) {
  char *s = SLIM; SLIM = s - 16384;  /* a little headroom to build the exception */
  Value m = getattr_(E_RecursionError, N___name__); (void)m;
  SLIM = s; throw_(E_RecursionError, "maximum recursion depth exceeded");
}

/* ---------- strings ---------- */
static int64_t cpcount(const char *s, int64_t n) { int64_t c = 0; for (int64_t i = 0; i < n; i++) c += (s[i] & 0xC0) != 0x80; return c; }
static Value str_own(char *s, int64_t n) { Str *r = NEW(Str); r->s = s; r->n = n; r->cp = cpcount(s, n); return P(T_STR, r); }
static Value CH[128];
static Value strn(const char *s, int64_t n) {
  if (n == 1 && (unsigned char)*s < 128 && CH[(int)*s].tag) return CH[(int)*s];
  char *p = xalloc(n + 1); if (n) memcpy(p, s, n); return str_own(p, n);
}
static Value cstr(const char *s) { return strn(s, strlen(s)); }
static Value concat(Str *a, Str *b) {
  /* a trailing buffer with spare room makes s += x amortised O(1) */
  if (!a->n) return P(T_STR, b); if (!b->n) return P(T_STR, a);
  int64_t n = a->n + b->n; Buf *bf = a->b; Str *r = NEW(Str);
  if (!(bf && a->s + a->n == bf->data + bf->used && bf->used + b->n <= bf->cap)) {
    if (n < 64) { r->s = xalloc(n + 1); memcpy(r->s, a->s, a->n); memcpy(r->s + a->n, b->s, b->n); r->n = n; r->cp = a->cp + b->cp; return P(T_STR, r); }
    bf = xalloc(sizeof(Buf) + 2 * n); bf->cap = 2 * n; memcpy(bf->data, a->s, a->n); bf->used = a->n;
    r->s = bf->data;
  } else r->s = a->s;
  memcpy(bf->data + bf->used, b->s, b->n); bf->used += b->n;
  r->b = bf; r->n = n; r->cp = a->cp + b->cp; return P(T_STR, r);
}
typedef struct { char *s; int64_t n, cap; } SB;
static void sbn(SB *b, const char *s, int64_t n) {
  if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; b->s = oom(realloc(b->s, b->cap)); }
  if (n) memcpy(b->s + b->n, s, n); b->n += n; b->s[b->n] = 0;
}
static void sbs(SB *b, const char *s) { sbn(b, s, strlen(s)); }
static void sbv(SB *b, Value s) { sbn(b, s.s->s, s.s->n); }
static Value sbdone(SB *b) { Value v = strn(b->s ? b->s : "", b->n); free(b->s); return v; }
static int64_t cpoff(Str *s, int64_t i) { /* code point index -> byte offset */
  if (s->n == s->cp) return i;
  int64_t o = 0; while (i > 0 && o < s->n) { o++; while (o < s->n && (s->s[o] & 0xC0) == 0x80) o++; i--; } return o;
}
static Value substr(Str *s, int64_t a, int64_t b) {
  if (a >= b) return strn("", 0);
  int64_t x = cpoff(s, a), y = s->n == s->cp ? b : cpoff(s, b); return strn(s->s + x, y - x);
}
static char *zstr(Str *s) { char *p = xalloc(s->n + 1); memcpy(p, s->s, s->n); return p; }
static int streq(Str *a, Str *b) { return a == b || (a->n == b->n && !memcmp(a->s, b->s, a->n)); }

/* ---------- lists and tuples ---------- */
static List *newlist(int64_t cap) { List *l = NEW(List); if (cap) { l->a = oom(malloc(cap * sizeof(Value))); l->cap = cap; } return l; }
static inline void push(List *l, Value v) {
  if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 4; l->a = oom(realloc(l->a, l->cap * sizeof(Value))); }
  l->a[l->n++] = v;
}
static Value tuple(int64_t n, const Value *a) {
  List *l = NEW(List); l->n = l->cap = n; l->a = xalloc(n * sizeof(Value)); if (n) memcpy(l->a, a, n * sizeof(Value)); return P(T_TUPLE, l);
}
static Value list(int64_t n, const Value *a) { List *l = newlist(n); l->n = n; if (n) memcpy(l->a, a, n * sizeof(Value)); return P(T_LIST, l); }
static void extend(List *l, Value v) {
  if (v.tag == T_LIST || v.tag == T_TUPLE) { int64_t n = v.l->n; for (int64_t i = 0; i < n; i++) push(l, v.l->a[i]); return; }
  Iter *it = iter_(v).it; Value x; while (iternext(it, &x)) push(l, x);
}
static List *tolist(Value v) { if (v.tag == T_LIST || v.tag == T_TUPLE) return v.l; List *l = newlist(0); extend(l, v); return l; }

/* ---------- dicts and sets ---------- */
static uint64_t mix(uint64_t x) { x ^= x >> 32; x *= 0xd6e8feb86659fd93ull; x ^= x >> 32; x *= 0xd6e8feb86659fd93ull; return x ^ (x >> 32); }
static Value cls_lookup(Class *c, Value name);
static uint64_t hash(Value v) {
  switch (v.tag) {
    case T_STR: { Str *s = v.s; if (!s->h) { uint64_t h = 1469598103934665603ull; for (int64_t i = 0; i < s->n; i++) h = (h ^ (unsigned char)s->s[i]) * 1099511628211ull; s->h = mix(h) | 1; } return s->h; }
    case T_INT: case T_BOOL: return mix(v.i);
    case T_NONE: return 0x9e3779b97f4a7c15ull;
    case T_FLOAT: if (v.f == floor(v.f) && fabs(v.f) < 9e18) return mix((int64_t)v.f); return mix((uint64_t)v.i);
    case T_TUPLE: { uint64_t h = 0x345678; for (int64_t i = 0; i < v.l->n; i++) h = mix(h * 31 + hash(v.l->a[i])); return h; }
    case T_OBJ: { Value f = cls_lookup(v.o->c, N___hash__);
      if (f.tag) return mix(call(f, 1, &v, NULL).i);
      if (cls_lookup(v.o->c, N___eq__).tag) break; return mix((uint64_t)(uintptr_t)v.p); }
    case T_LIST: case T_DICT: case T_SET: break;
    default: return mix((uint64_t)(uintptr_t)v.p);
  }
  throw_(E_TypeError, "unhashable type: '%s'", tname(v));
}
static Dict *newdict(void) { return NEW(Dict); }
static int64_t dfindh(Dict *d, Value k, uint64_t h) {
#define HIT(E) ((E)->h == h && (E)->k.tag && (((E)->k.tag == k.tag && (E)->k.i == k.i) || eq((E)->k, k)))
  if (!d->isz) { for (int64_t i = 0; i < d->used; i++) if (HIT(&d->e[i])) return i; return -1; }
  for (uint64_t p = h & (d->isz - 1);; p = (p + 1) & (d->isz - 1)) { int32_t i = d->idx[p]; if (i < 0) return -1; if (HIT(&d->e[i])) return i; }
}
static void drehash(Dict *d) {
  int64_t cap = 4; while (cap < d->n * 2) cap *= 2;
  Ent *e = oom(malloc(cap * sizeof(Ent))); int64_t j = 0;
  for (int64_t i = 0; i < d->used; i++) if (d->e[i].k.tag) e[j++] = d->e[i];
  free(d->e); free(d->idx); d->e = e; d->used = j; d->cap = cap; d->idx = NULL; d->isz = 0;
  if (cap > 8) {
    d->isz = cap * 2; d->idx = oom(malloc(d->isz * sizeof(int32_t))); memset(d->idx, 255, d->isz * sizeof(int32_t));
    for (int64_t i = 0; i < j; i++) { uint64_t p = e[i].h & (d->isz - 1); while (d->idx[p] >= 0) p = (p + 1) & (d->isz - 1); d->idx[p] = i; }
  }
}
static void dset(Dict *d, Value k, Value v) {
  uint64_t h = hash(k); int64_t i = dfindh(d, k, h); if (i >= 0) { d->e[i].v = v; return; }
  if (d->used == d->cap) drehash(d);
  if (d->isz) { uint64_t p = h & (d->isz - 1); while (d->idx[p] >= 0) p = (p + 1) & (d->isz - 1); d->idx[p] = d->used; }
  d->e[d->used++] = (Ent){k, v, h}; d->n++;
}
static Value dget(Dict *d, Value k) { if (!d) return UNBOUND; uint64_t h = hash(k); if (!d->n) return UNBOUND; int64_t i = dfindh(d, k, h); return i < 0 ? UNBOUND : d->e[i].v; }
static Value ddel(Dict *d, Value k) { int64_t i = dfindh(d, k, hash(k)); if (i < 0) return UNBOUND; Value v = d->e[i].v; d->e[i].k = UNBOUND; d->n--; return v; }
#define DEACH(d, i) for (int64_t i = 0; i < (d)->used; i++) if ((d)->e[i].k.tag)
static void dclear(Dict *d) { free(d->e); free(d->idx); memset(d, 0, sizeof *d); }
static Dict *dcopy(Dict *s) { Dict *d = newdict(); DEACH(s, i) dset(d, s->e[i].k, s->e[i].v); return d; }
static Dict *toset(Value v) { if (v.tag == T_SET || v.tag == T_DICT) return v.d; Dict *d = newdict(); Iter *it = iter_(v).it; Value x; while (iternext(it, &x)) dset(d, x, NONE); return d; }
static void dupdate(Dict *d, Value v) {
  if (v.tag == T_DICT) { DEACH(v.d, i) dset(d, v.d->e[i].k, v.d->e[i].v); return; }
  Iter *it = iter_(v).it; Value x; while (iternext(it, &x)) { List *p = tolist(x); if (p->n != 2) throw_(E_ValueError, "dictionary update sequence element has length %ld; 2 is required", (long)p->n); dset(d, p->a[0], p->a[1]); }
}
static Dict *INTERN;
static Value intern(const char *s, int64_t n) { Value v = strn(s, n), r = dget(INTERN, v); if (r.tag) return r; dset(INTERN, v, v); return v; }

/* ---------- exceptions ---------- */
static Value newobj(Class *c) { Obj *o = NEW(Obj); o->c = c; o->d = newdict(); return P(T_OBJ, o); }
static void uncaught(Value e) {
  fflush(stdout);
  if (e.o->c == E_SystemExit.c) {
    Value a = dget(e.o->d, N_args); if (!a.l->n || a.l->a[0].tag == T_NONE) exit(0);
    if (a.l->a[0].tag == T_INT) exit((int)a.l->a[0].i);
    Value s = str_(a.l->a[0]); fprintf(stderr, "%.*s\n", (int)s.s->n, s.s->s); exit(1);
  }
  Value s = str_(e);
  fprintf(stderr, "Traceback (most recent call last):\n  File \"%s\", line %d\n%s%s%.*s\n", SRCNAME, e.o->line, e.o->c->name, s.s->n ? ": " : "", (int)s.s->n, s.s->s);
  exit(1);
}
static void raise_(Value e) {
  if (e.tag == T_CLASS && e.c->isexc) e = call(e, 0, NULL, NULL);
  if (e.tag != T_OBJ || !e.o->c->isexc) throw_(E_TypeError, "exceptions must derive from BaseException");
  if (!e.o->line) e.o->line = LN;
  if (!H) uncaught(e);
  EXC = e; Handler *h = H; H = h->prev; JUMP(h->jb);
}
static void throwv(Value cls, Value arg) { Value o = newobj(cls.c); dset(o.o->d, N_args, tuple(1, &arg)); raise_(o); }
static void throw_(Value cls, const char *fmt, ...) { char b[512]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap); throwv(cls, cstr(b)); __builtin_unreachable(); }
static int subclass(Class *c, Class *b) { for (int i = 0; i < c->nmro; i++) if (c->mro[i] == b) return 1; return 0; }
static int exc_match(Value e, Value t) {
  if (t.tag == T_TUPLE) { for (int64_t i = 0; i < t.l->n; i++) if (exc_match(e, t.l->a[i])) return 1; return 0; }
  if (t.tag != T_CLASS) throw_(E_TypeError, "catching classes that do not inherit from BaseException is not allowed");
  return subclass(e.o->c, t.c);
}
static Value nameerr(const char *n, int local) {
  if (local) throw_(E_UnboundLocalError, "cannot access local variable '%s' where it is not associated with a value", n);
  throw_(E_NameError, "name '%s' is not defined", n);
}
static inline Value chk(Value v, const char *n) { if (LIKELY(v.tag)) return v; return nameerr(n, 0); }
static inline Value chkl(Value v, const char *n) { if (LIKELY(v.tag)) return v; return nameerr(n, 1); }

/* ---------- classes, attributes, calls ---------- */
static Value mkclass(const char *name, int nb, Value *b) {
  Class *c = NEW(Class); c->name = name; c->d = newdict(); c->bases = newlist(nb);
  int tot = 1; for (int i = 0; i < nb; i++) { if (b[i].tag != T_CLASS) throw_(E_TypeError, "py2c: cannot subclass built-in type"); tot += b[i].c->nmro + 1; push(c->bases, b[i]); c->isexc |= b[i].c->isexc; c->hasprop |= b[i].c->hasprop; }
  c->mro = xalloc(tot * sizeof(Class *)); c->mro[c->nmro++] = c;
  /* C3 linearisation */
  int ns = nb + 1; Class ***seq = xalloc(ns * sizeof(*seq)); int *len = xalloc(ns * sizeof(int));
  for (int i = 0; i < nb; i++) { seq[i] = b[i].c->mro; len[i] = b[i].c->nmro; }
  seq[nb] = xalloc((nb + 1) * sizeof(Class *)); len[nb] = nb; for (int i = 0; i < nb; i++) seq[nb][i] = b[i].c;
  for (;;) {
    Class *pick = NULL; int left = 0;
    for (int i = 0; i < ns && !pick; i++) if (len[i]) { left = 1; Class *k = seq[i][0]; int ok = 1;
      for (int j = 0; j < ns; j++) for (int m = 1; m < len[j]; m++) if (seq[j][m] == k) ok = 0;
      if (ok) pick = k; }
    if (!left) break; if (!pick) throw_(E_TypeError, "Cannot create a consistent method resolution order (MRO)");
    c->mro[c->nmro++] = pick; for (int i = 0; i < ns; i++) if (len[i] && seq[i][0] == pick) { seq[i]++; len[i]--; }
  }
  return P(T_CLASS, c);
}
static Value cls_lookup(Class *c, Value name) { for (int i = 0; i < c->nmro; i++) { Value v = dget(c->mro[i]->d, name); if (v.tag) return v; } return UNBOUND; }
static void cls_set(Value c, Value name, Value v) { if (v.tag == T_PROP) c.c->hasprop = 1; dset(c.c->d, name, v); }
static Value mkfn(const FnDef *d, Value **cells, Value *defaults, Class *owner) { Fn *f = NEW(Fn); f->def = d; f->cells = cells; f->defaults = defaults; f->owner = owner; return P(T_FN, f); }
static Value setowner(Value f, Value c) { f.fn->owner = c.c; return f; }
static Value mkgen(Fn *f, Value *args);
static int nslots(const FnDef *d) { return d->npos + d->nkwo + d->var + d->kw; }
static void bind(Fn *f, int n, Value *a, Dict *kw, Value *out) {
  const FnDef *d = f->def; int np = d->npos, nn = np + d->nkwo;
  for (int i = 0; i < nn; i++) out[i] = i < n && i < np ? a[i] : UNBOUND;
  if (n > np && !d->var) throw_(E_TypeError, "%s() takes %d positional argument%s but %d %s given", d->name, np, np == 1 ? "" : "s", n, n == 1 ? "was" : "were");
  if (d->var) out[nn] = n > np ? tuple(n - np, a + np) : tuple(0, NULL);
  Dict *extra = NULL; if (d->kw) { extra = newdict(); out[nn + d->var] = P(T_DICT, extra); }
  if (kw) DEACH(kw, i) {
    Str *k = kw->e[i].k.s; int j = 0; while (j < nn && !(strlen(d->params[j]) == (size_t)k->n && !memcmp(d->params[j], k->s, k->n))) j++;
    if (j < nn) { if (out[j].tag) throw_(E_TypeError, "%s() got multiple values for argument '%s'", d->name, d->params[j]); out[j] = kw->e[i].v; }
    else if (extra) dset(extra, kw->e[i].k, kw->e[i].v);
    else throw_(E_TypeError, "%s() got an unexpected keyword argument '%.*s'", d->name, (int)k->n, k->s);
  }
  int miss = 0, first = -1; char names[256]; int k = 0; names[0] = 0;
  for (int i = 0; i < nn; i++) if (!out[i].tag) { if (f->defaults && f->defaults[i].tag) { out[i] = f->defaults[i]; continue; } if (first < 0) first = i; if ((i < np) == (first < np)) miss++; }
  if (miss) {
    for (int i = first, j = 0; i < (first < np ? np : nn) && k < 200; i++) if (!out[i].tag) { j++; k += snprintf(names + k, sizeof names - k, "%s'%.40s'", j == 1 ? "" : j < miss ? ", " : miss == 2 ? " and " : ", and ", d->params[i]); }
    throw_(E_TypeError, "%s() missing %d required %s argument%s: %s", d->name, miss, first < np ? "positional" : "keyword-only", miss == 1 ? "" : "s", names);
  }
}
static inline Value call_fn(Fn *f, int n, Value *a, Dict *kw) {
  const FnDef *d = f->def;
  if (LIKELY(!kw && n == d->npos && !d->nkwo && !d->var && !d->kw)) return d->gen ? mkgen(f, a) : d->code(f, a);
  Value out[nslots(d) + 1]; bind(f, n, a, kw, out); return d->gen ? mkgen(f, out) : d->code(f, out);
}
static Value bound(Value self, Value f) { Pair *p = NEW(Pair); p->a = self; p->b = f; return P(T_BOUND, p); }
static Value bmethod(Value o, int mid, int n, Value *a, Dict *kw);
static Value bind_attr(Value v, Value self, Class *c) { /* descriptor protocol for the kinds we have */
  switch (v.tag) {
    case T_FN: return self.tag ? bound(self, v) : v;
    case T_BUILTIN: return v.b->method && self.tag ? bound(self, v) : v;
    case T_PROP: return self.tag ? call(v.pr->a, 1, &self, NULL) : v;
    case T_STATIC: return v.pr->a;
    case T_CLSM: return bound(P(T_CLASS, c), v.pr->a);
  } return v;
}
extern Builtin o_object_init;
static Value call(Value f, int n, Value *a, Dict *kw) {
  switch (f.tag) {
    case T_FN: return call_fn(f.fn, n, a, kw);
    case T_BUILTIN: if (!f.b->f) break; return f.b->f(n, a, kw);
    case T_BOUND: { Pair *p = f.pr; if (p->mid) return bmethod(p->a, p->mid, n, a, kw);
      Value b[n + 1]; b[0] = p->a; if (n) memcpy(b + 1, a, n * sizeof(Value)); return call(p->b, n + 1, b, kw); }
    case T_CLASS: {
      Value o = newobj(f.c); if (f.c->isexc) dset(o.o->d, N_args, tuple(n, a));
      Value init = cls_lookup(f.c, N___init__);
      if (init.tag == T_BUILTIN && init.b == &o_object_init) { if (n || kw) throw_(E_TypeError, "%s() takes no arguments", f.c->name); return o; }
      Value b[n + 1]; b[0] = o; if (n) memcpy(b + 1, a, n * sizeof(Value)); call(init, n + 1, b, kw); return o; }
    case T_OBJ: { Value m = cls_lookup(f.o->c, N___call__); if (m.tag) return call(bind_attr(m, f, f.o->c), n, a, kw); }
  }
  throw_(E_TypeError, "'%s' object is not callable", tname(f));
}
static Value dunder(Value o, Value name, int n, Value *a) { /* UNBOUND if the method does not exist */
  if (o.tag != T_OBJ) return UNBOUND; Value m = cls_lookup(o.o->c, name); if (!m.tag || m.tag == T_NONE) return UNBOUND;
  Value b[n + 1]; b[0] = o; if (n) memcpy(b + 1, a, n * sizeof(Value));
  return m.tag == T_FN ? call_fn(m.fn, n + 1, b, NULL) : call(bind_attr(m, o, o.o->c), n, a, NULL);
}

/* methods of built-in types: name, bitmask of types that have it */
#define mL (1 << T_LIST)
#define mS (1 << T_STR)
#define mD (1 << T_DICT)
#define mE (1 << T_SET)
#define mT (1 << T_TUPLE)
#define METHODS(X) \
  X(append, mL) X(extend, mL) X(insert, mL) X(pop, mL|mD|mE) X(remove, mL|mE) X(clear, mL|mD|mE) X(index, mL|mS|mT) \
  X(count, mL|mS|mT) X(sort, mL) X(reverse, mL) X(copy, mL|mD|mE) X(upper, mS) X(lower, mS) X(strip, mS) X(lstrip, mS) \
  X(rstrip, mS) X(split, mS) X(join, mS) X(replace, mS) X(startswith, mS) X(endswith, mS) X(find, mS) X(rfind, mS) \
  X(isdigit, mS) X(isalpha, mS) X(isalnum, mS) X(isspace, mS) X(isupper, mS) X(islower, mS) X(title, mS) X(capitalize, mS) \
  X(swapcase, mS) X(zfill, mS) X(ljust, mS) X(rjust, mS) X(center, mS) X(format, mS) X(splitlines, mS) X(partition, mS) \
  X(removeprefix, mS) X(removesuffix, mS) X(get, mD) X(keys, mD) X(values, mD) X(items, mD) X(setdefault, mD) X(update, mD|mE) \
  X(popitem, mD) X(add, mE) X(discard, mE) X(union, mE) X(intersection, mE) X(difference, mE) X(symmetric_difference, mE) \
  X(issubset, mE) X(issuperset, mE) X(isdisjoint, mE) X(send, 1 << T_ITER) X(is_integer, 1 << T_FLOAT) X(bit_length, 1 << T_INT)
enum { M_none,
#define X(n, m) M_##n,
METHODS(X)
#undef X
M_count_ };
static const char *MNAME[] = { "",
#define X(n, m) #n,
METHODS(X)
#undef X
};
static const int MMASK[] = { 0,
#define X(n, m) m,
METHODS(X)
#undef X
};
static int is_name(Value a, Value b) { return streq(a.s, b.s); }
static Value typeobj(Value v);
static Value find_attr(Value o, Value name) {
  switch (o.tag) {
    case T_OBJ: {
      if (o.o->c->hasprop) { Value p = cls_lookup(o.o->c, name); if (p.tag == T_PROP) return bind_attr(p, o, o.o->c); }
      Value v = dget(o.o->d, name); if (v.tag) return v;
      v = cls_lookup(o.o->c, name); if (v.tag) return bind_attr(v, o, o.o->c);
      if (is_name(name, N___class__)) return P(T_CLASS, o.o->c);
      if (is_name(name, N___dict__)) return P(T_DICT, o.o->d);
      if (exc_match(o, E_StopIteration) && is_name(name, N_value)) { Value a = dget(o.o->d, N_args); return a.l->n ? a.l->a[0] : NONE; }
      return dunder(o, N___getattr__, 1, &name); }
    case T_CLASS: {
      if (is_name(name, N___name__)) return cstr(o.c->name);
      Value v = cls_lookup(o.c, name); return v.tag ? bind_attr(v, UNBOUND, o.c) : v; }
    case T_SUPER: { Value self = o.pr->a; Class *c = self.tag == T_CLASS ? self.c : self.o->c; int i = 0; while (i < c->nmro && c->mro[i] != o.pr->b.c) i++;
      for (i++; i < c->nmro; i++) { Value v = dget(c->mro[i]->d, name); if (v.tag) return bind_attr(v, self.tag == T_CLASS ? UNBOUND : self, c); } return UNBOUND; }
    case T_MODULE: return dget(o.pr->a.d, name);
    case T_FN: if (is_name(name, N___name__)) return cstr(o.fn->def->name); if (is_name(name, N___doc__)) return NONE; return UNBOUND;
    case T_BUILTIN: if (is_name(name, N___name__)) return cstr(o.b->name); return UNBOUND;
    case T_PROP: if (is_name(name, N_setter)) { extern Builtin o_prop_setter; return bound(o, P(T_BUILTIN, &o_prop_setter)); } return UNBOUND;
  }
  if (is_name(name, N___class__)) return typeobj(o);
  for (int m = 1; m < M_count_; m++) if ((MMASK[m] >> o.tag & 1) && strlen(MNAME[m]) == (size_t)name.s->n && !memcmp(MNAME[m], name.s->s, name.s->n)) { Value b = bound(o, NONE); b.pr->mid = m; return b; }
  return UNBOUND;
}
static Value getattr_(Value o, Value name) {
  Value v; if (o.tag == T_OBJ && !o.o->c->hasprop && (v = dget(o.o->d, name)).tag) return v;
  v = find_attr(o, name); if (v.tag) return v;
  if (o.tag == T_CLASS) throw_(E_AttributeError, "type object '%s' has no attribute '%.*s'", o.c->name, (int)name.s->n, name.s->s);
  throw_(E_AttributeError, "'%s' object has no attribute '%.*s'", tname(o), (int)name.s->n, name.s->s);
}
static void setattr_(Value o, Value name, Value v) {
  if (o.tag == T_OBJ) {
    if (o.o->c->hasprop) { Value p = cls_lookup(o.o->c, name); if (p.tag == T_PROP) { if (!p.pr->b.tag) throw_(E_AttributeError, "property '%.*s' of '%s' object has no setter", (int)name.s->n, name.s->s, o.o->c->name); Value a[2] = {o, v}; call(p.pr->b, 2, a, NULL); return; } }
    dset(o.o->d, name, v);
  } else if (o.tag == T_CLASS) cls_set(o, name, v);
  else throw_(E_AttributeError, "'%s' object has no attribute '%.*s'", tname(o), (int)name.s->n, name.s->s);
}
static void delattr_(Value o, Value name) { if (o.tag != T_OBJ || !ddel(o.o->d, name).tag) throw_(E_AttributeError, "'%s' object has no attribute '%.*s'", tname(o), (int)name.s->n, name.s->s); }
/* obj.name(args): a[0] is obj, n counts the real arguments */
static Value callm(Value name, int mid, int n, Value *a, Dict *kw) {
  Value o = a[0];
  if (o.tag == T_LIST && mid == M_append && n == 1 && !kw) { push(o.l, a[1]); return NONE; }
  if (mid && (MMASK[mid] >> o.tag & 1)) return bmethod(o, mid, n, a + 1, kw);
  if (o.tag == T_OBJ) { Value v = dget(o.o->d, name); if (v.tag) return call(v, n, a + 1, kw); v = cls_lookup(o.o->c, name); if (v.tag == T_FN) return call_fn(v.fn, n + 1, a, kw); }
  return call(getattr_(o, name), n, a + 1, kw);
}
static Value mk_super(Class *owner, Value self) { if (!owner) throw_(E_RuntimeError, "super(): no arguments"); Pair *p = NEW(Pair); p->a = self; p->b = P(T_CLASS, owner); return P(T_SUPER, p); }

/* ---------- generators: each runs on its own small stack ---------- */
#define GSTACK (256 * 1024)
struct Gen { Fn *fn; Value *args; int state, raised; jmp_buf gj, cj; char *stack; struct Co *co; Value val, sent, ret; Handler *hs; };
enum { K_SEQ, K_STR, K_DICT, K_RANGE, K_GEN, K_OBJ, K_ENUM, K_ZIP, K_MAP, K_FILTER, K_REV, K_CALLABLE };
struct Iter { int k, ns; int64_t i, n; Value a, f; Iter **sub; Gen *g; };
static char *FREESTACK; static Gen *STARTING;
static Value mkiter(int k, Value a) { Iter *it = NEW(Iter); it->k = k; it->a = a; return P(T_ITER, it); }
static Value mkgen(Fn *f, Value *args) {
  Gen *g = NEW(Gen); int n = nslots(f->def); g->fn = f; g->args = xalloc(n * sizeof(Value)); if (n) memcpy(g->args, args, n * sizeof(Value));
  g->sent = g->ret = NONE; Value v = mkiter(K_GEN, NONE); v.it->g = g; return v;
}
static void gen_body(Gen *g) {
  Handler h; h.prev = NULL; H = &h;
  if (!CATCH(h.jb)) g->ret = g->fn->def->code(g->fn, g->args); else { CURG->val = EXC; CURG->raised = 1; }
  CURG->state = 3;
}
#ifdef _WIN32 /* generator stacks are Windows fibers, reused once a generator ends */
typedef struct Co { void *fiber, *caller; char *limit; struct Co *next; } Co;
static Co *FREECO;
static void CALLBACK gen_main(void *p) {
  Co *co = p; co->limit = (char *)__builtin_frame_address(0) - GSTACK + 65536;
  for (;;) { SLIM = co->limit; gen_body(CURG); SwitchToFiber(co->caller); }
}
static void gen_enter(Gen *g, int first) {
  if (first) {
    if (FREECO) { g->co = FREECO; FREECO = FREECO->next; }
    else { g->co = NEW(Co); g->co->fiber = CreateFiberEx(16384, GSTACK, 0, gen_main, g->co); if (!g->co->fiber) throw_(E_MemoryError, "too many live generators"); }
  }
  Co *co = g->co; g->state = 2; CURG = g; co->caller = GetCurrentFiber(); if (!first) { SLIM = co->limit; H = g->hs; }
  SwitchToFiber(co->fiber);
}
static void gen_leave(Gen *g) { SwitchToFiber(g->co->caller); }
static void gen_free(Gen *g) { g->co->next = FREECO; FREECO = g->co; g->co = NULL; }
#else
static void gen_main(void) { gen_body(STARTING); JUMP(CURG->cj); }
static void gen_enter(Gen *g, int first) {
  if (first) { if (FREESTACK) { g->stack = FREESTACK; FREESTACK = *(char **)FREESTACK; } else { g->stack = mmap(NULL, GSTACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0); if (g->stack == MAP_FAILED) { g->stack = NULL; throw_(E_MemoryError, "too many live generators"); } } }
  g->state = 2;
  if (!CATCH(g->cj)) {
    CURG = g; SLIM = g->stack + 49152;
    if (first) { static ucontext_t u; getcontext(&u); u.uc_stack.ss_sp = g->stack; u.uc_stack.ss_size = GSTACK; u.uc_link = NULL; STARTING = g; makecontext(&u, gen_main, 0); setcontext(&u); }
    H = g->hs; JUMP(g->gj);
  }
}
static void gen_leave(Gen *g) { if (!CATCH(g->gj)) JUMP(g->cj); }
static void gen_free(Gen *g) { *(char **)g->stack = FREESTACK; FREESTACK = g->stack; g->stack = NULL; }
#endif
static int resume(Gen *g, Value *out) {
  if (g->state == 3) return 0; if (g->state == 2) throw_(E_ValueError, "generator already executing");
  STACKCHK;
  Handler *sh = H; char *sl = SLIM; Gen *sg = CURG;
  gen_enter(g, g->state == 0);
  CURG = sg; SLIM = sl; H = sh;
  if (g->state == 3) { gen_free(g); if (!g->raised) return 0; g->raised = 0;
    if (exc_match(g->val, E_StopIteration)) throw_(E_RuntimeError, "generator raised StopIteration"); raise_(g->val); }
  *out = g->val; return 1;
}
static Value yield_(Value v) { Gen *g = CURG; g->val = v; g->hs = H; g->state = 1; gen_leave(g); g = CURG; Value r = g->sent; g->sent = NONE; return r; }

/* ---------- iteration ---------- */
static Value iter_(Value v) {
  switch (v.tag) {
    case T_ITER: return v;
    case T_LIST: case T_TUPLE: return mkiter(K_SEQ, v);
    case T_STR: return mkiter(K_STR, v);
    case T_DICT: case T_SET: { Value r = mkiter(K_DICT, v); r.it->n = v.d->n; return r; }
    case T_RANGE: return mkiter(K_RANGE, v);
    case T_OBJ: { Value r = dunder(v, N___iter__, 0, NULL); if (r.tag) { if (r.tag != T_OBJ) return iter_(r); return mkiter(K_OBJ, r); }
      if (cls_lookup(v.o->c, N___getitem__).tag) { r = mkiter(K_CALLABLE, v); return r; } }
  }
  throw_(E_TypeError, "'%s' object is not iterable", tname(v));
}
static Value getitem(Value o, Value k);
/* run f(a) and report whether it finished; 0 means it raised class `stop` */
static int guarded(Value stop, Value o, Value k, int how, Value *out) {
  Handler h; h.prev = H; H = &h;
  if (!CATCH(h.jb)) { Value r = how ? getitem(o, k) : dunder(o, N___next__, 0, NULL); H = h.prev; if (!r.tag) throw_(E_TypeError, "'%s' object is not an iterator", tname(o)); *out = r; return 1; }
  if (exc_match(EXC, stop)) return 0; raise_(EXC);
}
static int iternext(Iter *it, Value *out) {
  switch (it->k) {
    case K_SEQ: if (it->i >= it->a.l->n) return 0; *out = it->a.l->a[it->i++]; return 1;
    case K_RANGE: { Range *r = it->a.r; if (it->i >= r->n) return 0; *out = I(r->start + r->step * it->i++); return 1; }
    case K_STR: { Str *s = it->a.s; if (it->i >= s->n) return 0; int64_t j = it->i + 1; while (j < s->n && (s->s[j] & 0xC0) == 0x80) j++; *out = strn(s->s + it->i, j - it->i); it->i = j; return 1; }
    case K_DICT: { Dict *d = it->a.d; if (d->n != it->n) throw_(E_RuntimeError, it->a.tag == T_DICT ? "dictionary changed size during iteration" : "Set changed size during iteration");
      while (it->i < d->used && !d->e[it->i].k.tag) it->i++; if (it->i >= d->used) return 0; *out = d->e[it->i++].k; return 1; }
    case K_GEN: return resume(it->g, out);
    case K_OBJ: return guarded(E_StopIteration, it->a, NONE, 0, out);
    case K_CALLABLE: return guarded(E_IndexError, it->a, I(it->i++), 1, out);
    case K_ENUM: { Value t[2]; if (!iternext(it->sub[0], &t[1])) return 0; t[0] = I(it->i++); *out = tuple(2, t); return 1; }
    case K_ZIP: { Value t[it->ns + 1]; if (!it->ns) return 0; for (int i = 0; i < it->ns; i++) if (!iternext(it->sub[i], &t[i])) return 0; *out = tuple(it->ns, t); return 1; }
    case K_MAP: { Value t[it->ns + 1]; for (int i = 0; i < it->ns; i++) if (!iternext(it->sub[i], &t[i])) return 0; *out = call(it->f, it->ns, t, NULL); return 1; }
    case K_FILTER: while (iternext(it->sub[0], out)) if (truthy_slow(it->f.tag == T_NONE ? *out : call(it->f, 1, out, NULL))) return 1; return 0;
    case K_REV: if (it->i <= 0) return 0; it->i--; if (it->i >= it->a.l->n) return 0; *out = it->a.l->a[it->i]; return 1;
  } return 0;
}
static void unpack(Value v, int k, Value *out) {
  if (v.tag != T_LIST && v.tag != T_TUPLE) { Iter *it; if (v.tag < T_STR) throw_(E_TypeError, "cannot unpack non-iterable %s object", tname(v)); it = iter_(v).it; int n = 0; Value x;
    while (iternext(it, &x)) { if (n == k) throw_(E_ValueError, "too many values to unpack (expected %d)", k); out[n++] = x; }
    if (n < k) throw_(E_ValueError, "not enough values to unpack (expected %d, got %d)", k, n); return; }
  if (v.l->n > k) throw_(E_ValueError, "too many values to unpack (expected %d)", k);
  if (v.l->n < k) throw_(E_ValueError, "not enough values to unpack (expected %d, got %d)", k, (int)v.l->n);
  memcpy(out, v.l->a, k * sizeof(Value));
}
static void unpack_star(Value v, int before, int after, Value *out) {
  List *l = newlist(0); extend(l, v); if (l->n < before + after) throw_(E_ValueError, "not enough values to unpack (expected at least %d, got %d)", before + after, (int)l->n);
  for (int i = 0; i < before; i++) out[i] = l->a[i];
  out[before] = list(l->n - before - after, l->a + before);
  for (int i = 0; i < after; i++) out[before + 1 + i] = l->a[l->n - after + i];
}
static int iternext_unpack(Iter *it, int k, Value *out) { /* skips the temporary tuple for enumerate/zip */
  if (it->k == K_ENUM && k == 2) { if (!iternext(it->sub[0], &out[1])) return 0; out[0] = I(it->i++); return 1; }
  if (it->k == K_ZIP && k == it->ns) { for (int i = 0; i < k; i++) if (!iternext(it->sub[i], &out[i])) return 0; return 1; }
  Value v; if (!iternext(it, &v)) return 0; unpack(v, k, out); return 1;
}
static Value yield_from(Value v) { Value itv = iter_(v), x; while (iternext(itv.it, &x)) yield_(x); return itv.it->k == K_GEN ? itv.it->g->ret : NONE; }

/* ---------- conversion to text ---------- */
static void sbfloat(SB *b, double f) {
  if (isnan(f)) { sbs(b, "nan"); return; } if (isinf(f)) { sbs(b, f < 0 ? "-inf" : "inf"); return; }
  char t[40]; int p; for (p = 1; p <= 17; p++) { snprintf(t, sizeof t, "%.*e", p - 1, f); if (strtod(t, NULL) == f) break; } if (p > 17) p = 17;
  int e = atoi(strchr(t, 'e') + 1);
  if (e < -4 || e >= 16) { *strchr(t, 'e') = 0; sbs(b, t); snprintf(t, sizeof t, "e%c%02d", e < 0 ? '-' : '+', abs(e)); sbs(b, t); }
  else { int dec = p - 1 - e; snprintf(t, sizeof t, "%.*f", dec < 1 ? 1 : dec, f); sbs(b, t); }
}
static void sbrepr(SB *b, Value v) {
  char t[64];
  switch (v.tag) {
    case T_NONE: sbs(b, "None"); return; case T_BOOL: sbs(b, v.i ? "True" : "False"); return;
    case T_INT: snprintf(t, sizeof t, "%lld", (long long)v.i); sbs(b, t); return;
    case T_FLOAT: sbfloat(b, v.f); return;
    case T_STR: { Str *s = v.s; char q = memchr(s->s, '\'', s->n) && !memchr(s->s, '"', s->n) ? '"' : '\''; sbn(b, &q, 1);
      for (int64_t i = 0; i < s->n; i++) { unsigned char c = s->s[i];
        if (c == q || c == '\\') { t[0] = '\\'; t[1] = c; sbn(b, t, 2); } else if (c == '\n') sbs(b, "\\n"); else if (c == '\t') sbs(b, "\\t"); else if (c == '\r') sbs(b, "\\r");
        else if (c < 32 || c == 127) { snprintf(t, sizeof t, "\\x%02x", c); sbs(b, t); } else sbn(b, (char *)&c, 1); }
      sbn(b, &q, 1); return; }
    case T_LIST: case T_TUPLE: STACKCHK; sbs(b, v.tag == T_LIST ? "[" : "("); for (int64_t i = 0; i < v.l->n; i++) { if (i) sbs(b, ", "); sbrepr(b, v.l->a[i]); }
      if (v.tag == T_TUPLE && v.l->n == 1) sbs(b, ","); sbs(b, v.tag == T_LIST ? "]" : ")"); return;
    case T_DICT: case T_SET: { STACKCHK; if (v.tag == T_SET && !v.d->n) { sbs(b, "set()"); return; } int c = 0; sbs(b, "{"); DEACH(v.d, i) { if (c++) sbs(b, ", "); sbrepr(b, v.d->e[i].k); if (v.tag == T_DICT) { sbs(b, ": "); sbrepr(b, v.d->e[i].v); } } sbs(b, "}"); return; }
    case T_RANGE: snprintf(t, sizeof t, v.r->step == 1 ? "range(%lld, %lld)" : "range(%lld, %lld, %lld)", (long long)v.r->start, (long long)v.r->stop, (long long)v.r->step); sbs(b, t); return;
    case T_FN: sbs(b, "<function "); sbs(b, v.fn->def->name); break;
    case T_BUILTIN: if (v.b->tag) { sbs(b, "<class '"); sbs(b, v.b->name); sbs(b, "'>"); } else { sbs(b, "<built-in function "); sbs(b, v.b->name); sbs(b, ">"); } return;
    case T_CLASS: sbs(b, "<class '"); { int builtin_ = 0;
#define X(n, base) if (v.c == E_##n.c) builtin_ = 1;
      EXCS(X)
#undef X
      if (v.c != E_object.c && !builtin_) sbs(b, "__main__."); } sbs(b, v.c->name); sbs(b, "'>"); return;
    case T_OBJ: { Value r = dunder(v, N___repr__, 0, NULL); if (r.tag) { if (r.tag != T_STR) throw_(E_TypeError, "__repr__ returned non-string (type %s)", tname(r)); sbv(b, r); return; }
      if (v.o->c->isexc) { sbs(b, v.o->c->name); Value a = dget(v.o->d, N_args); if (a.l->n == 1) { sbs(b, "("); sbrepr(b, a.l->a[0]); sbs(b, ")"); } else sbrepr(b, a); return; }
      sbs(b, "<__main__."); sbs(b, v.o->c->name); sbs(b, " object"); break; }
    case T_ITER: sbs(b, v.it->k == K_GEN ? "<generator object" : "<iterator object"); break;
    case T_NOTIMPL: sbs(b, "NotImplemented"); return;
    default: sbs(b, "<"); sbs(b, tname(v)); sbs(b, " object");
  }
  snprintf(t, sizeof t, " at 0x%llx>", (unsigned long long)(uintptr_t)v.p); sbs(b, t);
}
static Value repr_(Value v) { SB b = {0}; sbrepr(&b, v); return sbdone(&b); }
static Value str_(Value v) {
  if (v.tag == T_STR) return v;
  if (v.tag == T_OBJ) { Value r = dunder(v, N___str__, 0, NULL); if (r.tag) { if (r.tag != T_STR) throw_(E_TypeError, "__str__ returned non-string (type %s)", tname(r)); return r; }
    if (v.o->c->isexc) { Value a = dget(v.o->d, N_args); if (!a.l->n) return strn("", 0); if (a.l->n > 1) return repr_(a); return exc_match(v, E_KeyError) ? repr_(a.l->a[0]) : str_(a.l->a[0]); } }
  return repr_(v);
}
static int isnum(Value v) { return v.tag == T_INT || v.tag == T_BOOL || v.tag == T_FLOAT; }
static int isint(Value v) { return v.tag == T_INT || v.tag == T_BOOL; }
static double tof(Value v) { if (v.tag == T_FLOAT) return v.f; if (isint(v)) return (double)v.i; Value r = dunder(v, N___float__, 0, NULL); if (r.tag) return r.f; throw_(E_TypeError, "must be real number, not %s", tname(v)); }
static int64_t toi(Value v) { if (isint(v)) return v.i; throw_(E_TypeError, "'%s' object cannot be interpreted as an integer", tname(v)); }
static Value format_(Value v, Value spec) {
  if (!spec.s->n) return str_(v);
  char *p = zstr(spec.s); const char *fill = " "; int fl = 1; char align = 0, sign = '-', type = 0, group = 0; int alt = 0, prec = -1; int64_t width = 0;
  int c0 = 1; while (p[0] && (p[c0] & 0xC0) == 0x80) c0++;
  if (p[0] && p[c0] && strchr("<>=^", p[c0])) { fill = p; fl = c0; align = p[c0]; p += c0 + 1; } else if (*p && strchr("<>=^", *p)) align = *p++;
  if (*p && strchr("+- ", *p)) sign = *p++; if (*p == '#') { alt = 1; p++; }
  if (*p == '0') { if (!align) { fill = "0"; fl = 1; align = '='; } p++; }
  while (isdigit((unsigned char)*p)) width = width * 10 + *p++ - '0';
  if (*p == ',' || *p == '_') group = *p++;
  if (*p == '.') { p++; prec = 0; while (isdigit((unsigned char)*p)) prec = prec * 10 + *p++ - '0'; }
  if (*p) type = *p++; if (*p) throw_(E_ValueError, "Invalid format specifier '%s'", zstr(spec.s));
  SB b = {0}; const char *sg = ""; int numeric = 0;
  if (v.tag == T_STR && (!type || type == 's')) { if (align == '=') align = '<'; Value s = prec >= 0 && prec < v.s->cp ? substr(v.s, 0, prec) : v; sbv(&b, s); }
  else if (isnum(v) && type != 's') {
    numeric = 1; char t[64]; int neg = 0;
    if (isint(v) && (!type || strchr("dnbxXoc", type))) {
      if (type == 'c') { t[0] = v.i; sbn(&b, t, 1); numeric = 0; } else {
      uint64_t u = v.i < 0 ? 0 - (uint64_t)v.i : v.i; neg = v.i < 0; int base = type == 'b' ? 2 : type == 'o' ? 8 : type == 'x' || type == 'X' ? 16 : 10; int i = 64; t[--i] = 0; char bt[80]; i = 79; bt[i] = 0;
      do { int d = u % base; bt[--i] = d < 10 ? '0' + d : (type == 'X' ? 'A' : 'a') + d - 10; u /= base; } while (u);
      if (alt && base != 10) { bt[--i] = type; bt[--i] = '0'; } sbs(&b, bt + i); }
    } else {
      double f = tof(v); neg = signbit(f) && !isnan(f); f = fabs(f); char big[400];
      if (!type) { if (prec < 0) sbfloat(&b, f); else { snprintf(big, sizeof big, "%.*g", prec ? prec : 1, f); sbs(&b, big); if (!strpbrk(big, ".en")) sbs(&b, ".0"); } }
      else if (strchr("feEgGF%", type)) { char fm[8] = {'%', '.', '*', type == '%' ? 'f' : type, 0}; if (prec > 300) prec = 300; int need = snprintf(NULL, 0, fm, prec < 0 ? 6 : prec, type == '%' ? f * 100 : f); char *q = xalloc(need + 1); sprintf(q, fm, prec < 0 ? 6 : prec, type == '%' ? f * 100 : f); sbs(&b, q); if (type == '%') sbs(&b, "%"); }
      else throw_(E_ValueError, "Unknown format code '%c' for object of type '%s'", type, tname(v));
    }
    sg = neg ? "-" : sign == '+' ? "+" : sign == ' ' ? " " : "";
    if (group) { int64_t d = 0; while (d < b.n && isdigit((unsigned char)b.s[d])) d++; SB g = {0}; for (int64_t i = 0; i < d; i++) { if (i && (d - i) % 3 == 0) sbn(&g, &group, 1); sbn(&g, b.s + i, 1); } sbn(&g, b.s + d, b.n - d); free(b.s); b = g; }
  } else if (v.tag == T_STR || isnum(v)) throw_(E_ValueError, "Unknown format code '%c' for object of type '%s'", type, tname(v));
  else throw_(E_TypeError, "unsupported format string passed to %s.__format__", tname(v));
  int64_t pad = width - cpcount(b.s ? b.s : "", b.n) - (int64_t)strlen(sg); if (pad < 0) pad = 0; if (!align) align = numeric ? '>' : '<';
  int64_t left = align == '>' ? pad : align == '^' ? pad / 2 : 0, right = align == '<' ? pad : align == '^' ? pad - pad / 2 : 0;
  SB o = {0}; while (left-- > 0) sbn(&o, fill, fl); sbs(&o, sg); if (align == '=') while (pad-- > 0) sbn(&o, fill, fl); sbn(&o, b.s, b.n); while (right-- > 0) sbn(&o, fill, fl); free(b.s); return sbdone(&o);
}
static Value joinn(int n, Value *a) { SB b = {0}; for (int i = 0; i < n; i++) sbv(&b, a[i]); return sbdone(&b); }
static Value percent(Str *f, Value args) { /* "..." % args */
  SB b = {0}; Value one[1] = {args}; int64_t n = 1, k = 0; Value *a = one; if (args.tag == T_TUPLE) { a = args.l->a; n = args.l->n; }
  for (int64_t i = 0; i < f->n; i++) {
    if (f->s[i] != '%') { sbn(&b, f->s + i, 1); continue; }
    if (++i >= f->n) throw_(E_ValueError, "incomplete format"); if (f->s[i] == '%') { sbs(&b, "%"); continue; }
    Value src; if (f->s[i] == '(') { int64_t j = i + 1; while (j < f->n && f->s[j] != ')') j++; src = getitem(args, strn(f->s + i + 1, j - i - 1)); i = j + 1; k = n = 1; } else src = UNBOUND;
    char sp[32]; int m = 0, left = 0; while (i < f->n && strchr("-+ 0#", f->s[i])) { if (f->s[i] == '-') left = 1; else if (m < 6) sp[m++] = f->s[i]; i++; }
    while (i < f->n && (isdigit((unsigned char)f->s[i]) || f->s[i] == '.') && m < 28) sp[m++] = f->s[i++];
    char t = i < f->n ? f->s[i] : 0; if (!src.tag) { if (k >= n) throw_(E_TypeError, "not enough arguments for format string"); src = a[k++]; }
    char full[40]; const char *al = left ? "<" : ">";
    if (t == 's' || t == 'r') { src = t == 's' ? str_(src) : repr_(src); snprintf(full, sizeof full, "%s%.*s", al, m, sp); }
    else if (t && strchr("diufFeEgGxXoc", t)) { if (!isnum(src)) throw_(E_TypeError, "%%%c format: a real number is required, not %s", t, tname(src)); if (strchr("diu", t)) { if (src.tag == T_FLOAT) src = I((int64_t)src.f); t = 'd'; } snprintf(full, sizeof full, "%s%.*s%c", left ? "<" : "", m, sp, t); }
    else throw_(E_ValueError, "unsupported format character '%c'", t);
    sbv(&b, format_(src, cstr(full)));
  }
  if (k < n && args.tag == T_TUPLE) throw_(E_TypeError, "not all arguments converted during string formatting"); return sbdone(&b);
}

/* ---------- comparison ---------- */
static const char *OPSYM[] = {"<", "<=", ">", ">="};
static int eq(Value a, Value b) {
  if (isnum(a) && isnum(b)) return a.tag != T_FLOAT && b.tag != T_FLOAT ? a.i == b.i : tof(a) == tof(b);
  if (a.tag == T_OBJ || b.tag == T_OBJ) { Value r = dunder(a, N___eq__, 1, &b); if (!r.tag || r.tag == T_NOTIMPL) r = dunder(b, N___eq__, 1, &a); if (r.tag && r.tag != T_NOTIMPL) return truthy_slow(r); return a.tag == b.tag && a.p == b.p; }
  if (a.tag != b.tag) return 0;
  switch (a.tag) {
    case T_NONE: case T_NOTIMPL: return 1; case T_STR: return streq(a.s, b.s);
    case T_LIST: case T_TUPLE: if (a.l == b.l) return 1; if (a.l->n != b.l->n) return 0; STACKCHK; for (int64_t i = 0; i < a.l->n; i++) if (!eq(a.l->a[i], b.l->a[i])) return 0; return 1;
    case T_DICT: case T_SET: if (a.d->n != b.d->n) return 0; DEACH(a.d, i) { int64_t j = dfindh(b.d, a.d->e[i].k, a.d->e[i].h); if (j < 0 || (a.tag == T_DICT && !eq(a.d->e[i].v, b.d->e[j].v))) return 0; } return 1;
    case T_RANGE: return a.r->n == b.r->n && (!a.r->n || (a.r->start == b.r->start && (a.r->n == 1 || a.r->step == b.r->step)));
    case T_BOUND: return a.pr->a.p == b.pr->a.p && a.pr->b.p == b.pr->b.p && a.pr->mid == b.pr->mid;
  } return a.p == b.p;
}
static int subset(Dict *a, Dict *b) { if (a->n > b->n) return 0; DEACH(a, i) if (dfindh(b, a->e[i].k, a->e[i].h) < 0) return 0; return 1; }
static Value rich(int op, Value a, Value b) {
#define CMP(x, y) B(op == 0 ? (x) < (y) : op == 1 ? (x) <= (y) : op == 2 ? (x) > (y) : (x) >= (y))
  if (isnum(a) && isnum(b)) { if (a.tag != T_FLOAT && b.tag != T_FLOAT) return CMP(a.i, b.i); double x = tof(a), y = tof(b); return CMP(x, y); }
  if (a.tag == T_STR && b.tag == T_STR) { int64_t m = a.s->n < b.s->n ? a.s->n : b.s->n; int c = memcmp(a.s->s, b.s->s, m); if (!c) return CMP(a.s->n, b.s->n); return CMP(c, 0); }
  if (a.tag == b.tag && (a.tag == T_LIST || a.tag == T_TUPLE)) { for (int64_t i = 0; i < a.l->n && i < b.l->n; i++) if (!eq(a.l->a[i], b.l->a[i])) return rich(op, a.l->a[i], b.l->a[i]); return CMP(a.l->n, b.l->n); }
  if (a.tag == T_SET && b.tag == T_SET) { int s = op < 2 ? subset(a.d, b.d) : subset(b.d, a.d); return B(s && (op & 1 || a.d->n != b.d->n)); }
  if (a.tag == T_OBJ || b.tag == T_OBJ) { Value nm[] = {N___lt__, N___le__, N___gt__, N___ge__}; Value r = dunder(a, nm[op], 1, &b); if (!r.tag || r.tag == T_NOTIMPL) r = dunder(b, nm[(op + 2) % 4], 1, &a); if (r.tag && r.tag != T_NOTIMPL) return r; }
  throw_(E_TypeError, "'%s' not supported between instances of '%s' and '%s'", OPSYM[op], tname(a), tname(b));
}
#define FASTCMP(name, op, sym) static inline Value name(Value a, Value b) { if (LIKELY(a.tag == T_INT && b.tag == T_INT)) return B(a.i sym b.i); if (a.tag == T_FLOAT && b.tag == T_FLOAT) return B(a.f sym b.f); return rich(op, a, b); }
FASTCMP(op_lt, 0, <) FASTCMP(op_le, 1, <=) FASTCMP(op_gt, 2, >) FASTCMP(op_ge, 3, >=)
static inline int eqf(Value a, Value b) { if (LIKELY(a.tag == T_INT && b.tag == T_INT)) return a.i == b.i; return eq(a, b); }
static inline Value op_eq(Value a, Value b) { return B(eqf(a, b)); }
static inline Value op_ne(Value a, Value b) { if (a.tag == T_OBJ) { Value r = dunder(a, N___ne__, 1, &b); if (r.tag && r.tag != T_NOTIMPL) return r; } return B(!eqf(a, b)); }
static inline Value op_is(Value a, Value b) { return B(a.tag == b.tag && (a.tag == T_NONE || a.tag == T_NOTIMPL || a.i == b.i)); }
static inline Value op_isnot(Value a, Value b) { return B(!op_is(a, b).i); }
static Value contains(Value x, Value c) {
  switch (c.tag) {
    case T_LIST: case T_TUPLE: for (int64_t i = 0; i < c.l->n; i++) if (eqf(c.l->a[i], x)) return B(1); return B(0);
    case T_DICT: case T_SET: return B(dfindh(c.d, x, hash(x)) >= 0);
    case T_STR: if (x.tag != T_STR) throw_(E_TypeError, "'in <string>' requires string as left operand, not %s", tname(x)); return B(!x.s->n || memmem(c.s->s, c.s->n, x.s->s, x.s->n) != NULL);
    case T_RANGE: if (isint(x)) { int64_t d = x.i - c.r->start; return B(d % c.r->step == 0 && d / c.r->step >= 0 && d / c.r->step < c.r->n); } break;
    case T_OBJ: { Value r = dunder(c, N___contains__, 1, &x); if (r.tag) return B(truthy_slow(r)); }
  }
  Iter *it = iter_(c).it; Value y; while (iternext(it, &y)) if (eq(x, y)) return B(1); return B(0);
}
static inline Value op_in(Value a, Value b) { return contains(a, b); }
static inline Value op_notin(Value a, Value b) { return B(!contains(a, b).i); }
static int64_t len_(Value v) {
  switch (v.tag) { case T_STR: return v.s->cp; case T_LIST: case T_TUPLE: return v.l->n; case T_DICT: case T_SET: return v.d->n; case T_RANGE: return v.r->n;
    case T_OBJ: { Value r = dunder(v, N___len__, 0, NULL); if (r.tag) return toi(r); } }
  throw_(E_TypeError, "object of type '%s' has no len()", tname(v));
}
static int truthy_slow(Value v) {
  switch (v.tag) { case T_BOOL: case T_INT: return v.i != 0; case T_NONE: return 0; case T_FLOAT: return v.f != 0; case T_STR: case T_LIST: case T_TUPLE: case T_DICT: case T_SET: case T_RANGE: return len_(v) != 0;
    case T_OBJ: { Value r = dunder(v, N___bool__, 0, NULL); if (r.tag) return truthy_slow(r); if (cls_lookup(v.o->c, N___len__).tag) return len_(v) != 0; } } return 1;
}
static inline int truthy(Value v) { return LIKELY(v.tag == T_BOOL || v.tag == T_INT) ? v.i != 0 : truthy_slow(v); }

/* ---------- arithmetic ---------- */
enum { ADD, SUB, MUL, DIV, FLOORDIV, MOD, POW, LSHIFT, RSHIFT, AND, OR, XOR, MATMUL };
static const char *BSYM[] = {"+", "-", "*", "/", "//", "%", "** or pow()", "<<", ">>", "&", "|", "^", "@"};
static const char *BNAME[] = {"add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "lshift", "rshift", "and", "or", "xor", "matmul"};
static Value BDUN[13][3];
static void ovf(void) { throw_(E_OverflowError, "integer result does not fit in 64 bits (py2c has no big integers)"); }
static Value repeat(Value s, int64_t k) {
  if (k < 0) k = 0;
  if (s.tag == T_STR) { SB b = {0}; for (int64_t i = 0; i < k; i++) sbv(&b, s); return sbdone(&b); }
  List *l = newlist(s.l->n * k); for (int64_t i = 0; i < k; i++) for (int64_t j = 0, n = s.l->n; j < n; j++) l->a[l->n++] = s.l->a[j]; return P(s.tag, l);
}
static double fmod_(double a, double b) { if (b == 0) throw_(E_ZeroDivisionError, "division by zero"); double r = fmod(a, b); if (r && (r < 0) != (b < 0)) r += b; else if (!r) r = copysign(0, b); return r; }
static Value setop(int op, Dict *a, Dict *b) {
  Dict *r = newdict();
  if (op == OR) { r = dcopy(a); DEACH(b, i) dset(r, b->e[i].k, NONE); }
  else { DEACH(a, i) if ((dfindh(b, a->e[i].k, a->e[i].h) >= 0) == (op == AND)) dset(r, a->e[i].k, NONE); if (op == XOR) DEACH(b, i) if (dfindh(a, b->e[i].k, b->e[i].h) < 0) dset(r, b->e[i].k, NONE); }
  return P(T_SET, r);
}
static Value binop(int op, Value a, Value b) {
  if (isint(a) && isint(b)) {
    int64_t x = a.i, y = b.i, r;
    switch (op) {
      case ADD: if (__builtin_add_overflow(x, y, &r)) ovf(); return I(r);
      case SUB: if (__builtin_sub_overflow(x, y, &r)) ovf(); return I(r);
      case MUL: if (__builtin_mul_overflow(x, y, &r)) ovf(); return I(r);
      case DIV: if (!y) throw_(E_ZeroDivisionError, "division by zero"); return F((double)x / (double)y);
      case FLOORDIV: if (!y) throw_(E_ZeroDivisionError, "integer division or modulo by zero"); if (y == -1) { if (x == INT64_MIN) ovf(); return I(-x); } r = x / y; if (x % y && (x < 0) != (y < 0)) r--; return I(r);
      case MOD: if (!y) throw_(E_ZeroDivisionError, "integer modulo by zero"); if (y == -1) return I(0); r = x % y; if (r && (r < 0) != (y < 0)) r += y; return I(r);
      case POW: if (y < 0) { if (!x) throw_(E_ZeroDivisionError, "zero to a negative power"); return F(pow((double)x, (double)y)); }
        r = 1; while (y) { if (y & 1 && __builtin_mul_overflow(r, x, &r)) ovf(); y >>= 1; if (y && __builtin_mul_overflow(x, x, &x)) ovf(); } return I(r);
      case LSHIFT: if (y < 0) throw_(E_ValueError, "negative shift count"); if (!x) return I(0); if (y > 62 || (x << y) >> y != x) ovf(); return I(x << y);
      case RSHIFT: if (y < 0) throw_(E_ValueError, "negative shift count"); return I(x >> (y > 63 ? 63 : y));
      case AND: r = x & y; goto bits; case OR: r = x | y; goto bits; case XOR: r = x ^ y;
      bits: return a.tag == T_BOOL && b.tag == T_BOOL ? B(r) : I(r);
    }
  } else if (isnum(a) && isnum(b)) {
    double x = tof(a), y = tof(b);
    switch (op) { case ADD: return F(x + y); case SUB: return F(x - y); case MUL: return F(x * y);
      case DIV: if (!y) throw_(E_ZeroDivisionError, "float division by zero"); return F(x / y);
      case MOD: return F(fmod_(x, y)); case FLOORDIV: { double m = fmod_(x, y); return F(floor((x - m) / y + 0.5)); }
      case POW: if (!x && y < 0) throw_(E_ZeroDivisionError, "zero to a negative power"); if (x < 0 && y != floor(y)) throw_(E_ValueError, "py2c: complex numbers are not supported"); { double r = pow(x, y); if (isinf(r) && !isinf(x) && !isinf(y)) throw_(E_OverflowError, "Numerical result out of range"); return F(r); } }
  }
  if (a.tag == T_STR && op == ADD) { if (b.tag == T_STR) return concat(a.s, b.s); if (b.tag != T_OBJ) throw_(E_TypeError, "can only concatenate str (not \"%s\") to str", tname(b)); }
  if (a.tag == T_STR && op == MOD) return percent(a.s, b);
  if (op == ADD && a.tag == b.tag && (a.tag == T_LIST || a.tag == T_TUPLE)) { List *l = newlist(a.l->n + b.l->n); extend(l, a); extend(l, b); return P(a.tag, l); }
  if (op == MUL) { if ((a.tag == T_STR || a.tag == T_LIST || a.tag == T_TUPLE) && isint(b)) return repeat(a, b.i); if ((b.tag == T_STR || b.tag == T_LIST || b.tag == T_TUPLE) && isint(a)) return repeat(b, a.i); }
  if (op == MUL && (a.tag == T_STR || a.tag == T_LIST || a.tag == T_TUPLE) && b.tag != T_OBJ) throw_(E_TypeError, "can't multiply sequence by non-int of type '%s'", tname(b));
  if (a.tag == T_SET && b.tag == T_SET && (op == SUB || op == AND || op == OR || op == XOR)) return setop(op, a.d, b.d);
  if (a.tag == T_DICT && b.tag == T_DICT && op == OR) { Dict *d = dcopy(a.d); dupdate(d, b); return P(T_DICT, d); }
  if (a.tag == T_OBJ || b.tag == T_OBJ) { Value r = dunder(a, BDUN[op][0], 1, &b); if (!r.tag || r.tag == T_NOTIMPL) r = dunder(b, BDUN[op][1], 1, &a); if (r.tag && r.tag != T_NOTIMPL) return r; }
  throw_(E_TypeError, "unsupported operand type(s) for %s: '%s' and '%s'", BSYM[op], tname(a), tname(b));
}
#define FASTOP(name, OP, chk_, sym) static inline Value name(Value a, Value b) { int64_t r; if (LIKELY(a.tag == T_INT && b.tag == T_INT && !chk_(a.i, b.i, &r))) return I(r); if (a.tag == T_FLOAT && b.tag == T_FLOAT) return F(a.f sym b.f); return binop(OP, a, b); }
FASTOP(op_add, ADD, __builtin_add_overflow, +) FASTOP(op_sub, SUB, __builtin_sub_overflow, -) FASTOP(op_mul, MUL, __builtin_mul_overflow, *)
static inline Value op_mod(Value a, Value b) { if (LIKELY(a.tag == T_INT && b.tag == T_INT && b.i > 0)) { int64_t r = a.i % b.i; return I(r < 0 ? r + b.i : r); } return binop(MOD, a, b); }
static inline Value op_floordiv(Value a, Value b) { if (LIKELY(a.tag == T_INT && b.tag == T_INT && b.i > 0)) return I(a.i / b.i - (a.i % b.i < 0)); return binop(FLOORDIV, a, b); }
static inline Value op_div(Value a, Value b) { if (a.tag == T_FLOAT && b.tag == T_FLOAT && b.f) return F(a.f / b.f); return binop(DIV, a, b); }
#define SLOWOP(name, OP) static inline Value name(Value a, Value b) { return binop(OP, a, b); }
SLOWOP(op_pow, POW) SLOWOP(op_lshift, LSHIFT) SLOWOP(op_rshift, RSHIFT) SLOWOP(op_and, AND) SLOWOP(op_or, OR) SLOWOP(op_xor, XOR) SLOWOP(op_matmul, MATMUL)
static Value inplace(int op, Value a, Value b) { /* containers and objects: a op= b */
  if (a.tag == T_LIST && op == ADD) { extend(a.l, b); return a; }
  if (a.tag == T_LIST && op == MUL) { *a.l = *repeat(a, toi(b)).l; return a; }
  if (a.tag == T_SET && b.tag == T_SET && op >= SUB) { if (op == OR) { DEACH(b.d, i) dset(a.d, b.d->e[i].k, NONE); } else { Dict *r = setop(op, a.d, b.d).d; *a.d = *r; } return a; }
  if (a.tag == T_DICT && op == OR) { dupdate(a.d, b); return a; }
  if (a.tag == T_OBJ) { Value r = dunder(a, BDUN[op][2], 1, &b); if (r.tag && r.tag != T_NOTIMPL) return r; }
  return binop(op, a, b);
}
#define AUG(OP, fast, a, b) ((a).tag <= T_STR ? fast(a, b) : inplace(OP, a, b))
static Value op_neg(Value a) { if (isint(a)) { if (a.i == INT64_MIN) ovf(); return I(-a.i); } if (a.tag == T_FLOAT) return F(-a.f); Value r = dunder(a, N___neg__, 0, NULL); if (r.tag) return r; throw_(E_TypeError, "bad operand type for unary -: '%s'", tname(a)); }
static Value op_pos(Value a) { if (isint(a)) return I(a.i); if (a.tag == T_FLOAT) return a; Value r = dunder(a, N___pos__, 0, NULL); if (r.tag) return r; throw_(E_TypeError, "bad operand type for unary +: '%s'", tname(a)); }
static Value op_invert(Value a) { if (isint(a)) return I(~a.i); Value r = dunder(a, N___invert__, 0, NULL); if (r.tag) return r; throw_(E_TypeError, "bad operand type for unary ~: '%s'", tname(a)); }

/* ---------- indexing ---------- */
static Value mkrange(int64_t a, int64_t b, int64_t s) {
  if (!s) throw_(E_ValueError, "range() arg 3 must not be zero"); Range *r = NEW(Range); r->start = a; r->stop = b; r->step = s;
  r->n = s > 0 ? (a < b ? (int64_t)(((uint64_t)b - (uint64_t)a - 1) / (uint64_t)s) + 1 : 0) : (a > b ? (int64_t)(((uint64_t)a - (uint64_t)b - 1) / (0 - (uint64_t)s)) + 1 : 0); return P(T_RANGE, r);
}
static int64_t fixidx(Value o, Value k, int64_t n) { if (!isint(k)) throw_(E_TypeError, "%s indices must be integers or slices, not %s", tname(o), tname(k)); int64_t i = k.i < 0 ? k.i + n : k.i; if (i < 0 || i >= n) throw_(E_IndexError, "%s index out of range", o.tag == T_STR ? "string" : o.tag == T_RANGE ? "range object" : tname(o)); return i; }
static Value getitem(Value o, Value k) {
  switch (o.tag) {
    case T_LIST: case T_TUPLE: if (LIKELY(k.tag == T_INT && (uint64_t)k.i < (uint64_t)o.l->n)) return o.l->a[k.i]; return o.l->a[fixidx(o, k, o.l->n)];
    case T_DICT: { Value v = dget(o.d, k); if (!v.tag) throwv(E_KeyError, k); return v; }
    case T_STR: { int64_t i = fixidx(o, k, o.s->cp); return substr(o.s, i, i + 1); }
    case T_RANGE: return I(o.r->start + o.r->step * fixidx(o, k, o.r->n));
    case T_OBJ: { Value r = dunder(o, N___getitem__, 1, &k); if (r.tag) return r; }
  } throw_(E_TypeError, "'%s' object is not subscriptable", tname(o));
}
static void setitem(Value o, Value k, Value v) {
  if (o.tag == T_LIST) { if (LIKELY(k.tag == T_INT && (uint64_t)k.i < (uint64_t)o.l->n)) o.l->a[k.i] = v; else { if (isint(k) && (k.i >= o.l->n || k.i < -o.l->n)) throw_(E_IndexError, "list assignment index out of range"); o.l->a[fixidx(o, k, o.l->n)] = v; } return; }
  if (o.tag == T_DICT) { dset(o.d, k, v); return; }
  Value a[2] = {k, v}; if (o.tag == T_OBJ && cls_lookup(o.o->c, N___setitem__).tag) { dunder(o, N___setitem__, 2, a); return; }
  throw_(E_TypeError, "'%s' object does not support item assignment", tname(o));
}
static void delitem(Value o, Value k) {
  if (o.tag == T_LIST) { int64_t i = fixidx(o, k, o.l->n); memmove(o.l->a + i, o.l->a + i + 1, (--o.l->n - i) * sizeof(Value)); return; }
  if (o.tag == T_DICT) { if (!ddel(o.d, k).tag) throwv(E_KeyError, k); return; }
  if (o.tag == T_OBJ && cls_lookup(o.o->c, N___delitem__).tag) { dunder(o, N___delitem__, 1, &k); return; }
  throw_(E_TypeError, "'%s' object doesn't support item deletion", tname(o));
}
static void slice_fix(int64_t n, Value lo, Value hi, Value st, int64_t *a, int64_t *b, int64_t *s) {
  *s = st.tag == T_NONE ? 1 : toi(st); if (!*s) throw_(E_ValueError, "slice step cannot be zero"); int64_t mn = *s < 0 ? -1 : 0, mx = *s < 0 ? n - 1 : n;
#define CL(v, d) (v.tag == T_NONE ? (d) : ({ int64_t q = toi(v); if (q < 0) q += n; q < mn ? mn : q > mx ? mx : q; }))
  *a = CL(lo, *s < 0 ? n - 1 : 0); *b = CL(hi, *s < 0 ? -1 : n);
}
static Value getslice(Value o, Value lo, Value hi, Value st) {
  int64_t a, b, s;
  if (o.tag != T_STR && o.tag != T_LIST && o.tag != T_TUPLE && o.tag != T_RANGE) throw_(E_TypeError, "'%s' object is not sliceable", tname(o));
  slice_fix(len_(o), lo, hi, st, &a, &b, &s);
  if (o.tag == T_STR) { if (s == 1) return substr(o.s, a, b); SB r = {0}; for (int64_t i = a; s > 0 ? i < b : i > b; i += s) sbv(&r, substr(o.s, i, i + 1)); return sbdone(&r); }
  if (o.tag == T_RANGE) return mkrange(o.r->start + a * o.r->step, o.r->start + b * o.r->step, s * o.r->step);
  if (s == 1) { if (b < a) b = a; return o.tag == T_LIST ? list(b - a, o.l->a + a) : tuple(b - a, o.l->a + a); }
  List *l = newlist(0); for (int64_t i = a; s > 0 ? i < b : i > b; i += s) push(l, o.l->a[i]); return P(o.tag, l);
}
static void setslice(Value o, Value lo, Value hi, Value st, Value v) {
  if (o.tag != T_LIST) throw_(E_TypeError, "'%s' object does not support slice assignment", tname(o)); int64_t a, b, s; slice_fix(o.l->n, lo, hi, st, &a, &b, &s);
  List *src = newlist(0); extend(src, v);
  if (s != 1) { int64_t c = mkrange(a, b, s).r->n; if (c != src->n) throw_(E_ValueError, "attempt to assign sequence of size %ld to extended slice of size %ld", (long)src->n, (long)c); for (int64_t i = 0; i < c; i++) o.l->a[a + i * s] = src->a[i]; return; }
  if (b < a) b = a; List *r = newlist(o.l->n + src->n); for (int64_t i = 0; i < a; i++) push(r, o.l->a[i]); extend(r, P(T_LIST, src)); for (int64_t i = b; i < o.l->n; i++) push(r, o.l->a[i]); free(o.l->a); *o.l = *r;
}
static void delslice(Value o, Value lo, Value hi, Value st) {
  if (o.tag != T_LIST) throw_(E_TypeError, "'%s' object doesn't support slice deletion", tname(o)); int64_t a, b, s; slice_fix(o.l->n, lo, hi, st, &a, &b, &s); Range *r = mkrange(a, b, s).r;
  int64_t j = 0; for (int64_t i = 0; i < o.l->n; i++) { int64_t d = i - a; int hit = r->n && d % s == 0 && d / s >= 0 && d / s < r->n; if (!hit) o.l->a[j++] = o.l->a[i]; } o.l->n = j;
}

/* ---------- built-in functions: DEF(name) makes `name` visible to compiled programs ---------- */
#define DEF(nm) static Value b_##nm(int n, Value *a, Dict *kw); Builtin o_##nm = {#nm, b_##nm}; static Value b_##nm(int n, Value *a, Dict *kw)
#define NARG(lo, hi) do { if (kw) throw_(E_TypeError, "%s() takes no keyword arguments", __func__ + 2); if (n < (lo) || n > (hi)) throw_(E_TypeError, "%s() got %d argument%s, expected %d to %d", __func__ + 2, n, n == 1 ? "" : "s", lo, hi); } while (0)
static Value kwpop(Dict *kw, Value k, Value dflt) { Value v = dget(kw, k); return v.tag ? v : dflt; }
static int less(Value a, Value b) { if (a.tag == T_INT && b.tag == T_INT) return a.i < b.i; return truthy(rich(0, a, b)); }
static void msort(Value *k, Value *v, Value *tk, Value *tv, int64_t n) {
  if (n < 9) { for (int64_t i = 1; i < n; i++) { Value x = k[i], y = v[i]; int64_t j = i; while (j && less(x, k[j - 1])) { k[j] = k[j - 1]; v[j] = v[j - 1]; j--; } k[j] = x; v[j] = y; } return; }
  int64_t m = n / 2; msort(k, v, tk, tv, m); msort(k + m, v + m, tk, tv, n - m); if (!less(k[m], k[m - 1])) return;
  memcpy(tk, k, m * sizeof(Value)); memcpy(tv, v, m * sizeof(Value)); int64_t i = 0, j = m, o = 0;
  while (i < m && j < n) { if (less(k[j], tk[i])) { k[o] = k[j]; v[o++] = v[j++]; } else { k[o] = tk[i]; v[o++] = tv[i++]; } }
  while (i < m) { k[o] = tk[i]; v[o++] = tv[i++]; }
}
static void rev(List *l) { for (int64_t i = 0, j = l->n - 1; i < j; i++, j--) { Value t = l->a[i]; l->a[i] = l->a[j]; l->a[j] = t; } }
static void sortlist(List *l, Dict *kw) {
  Value key = kwpop(kw, N_key, NONE); int r = truthy(kwpop(kw, N_reverse, B(0))); int64_t n = l->n; if (!n) return; if (r) rev(l);
  Value *b = oom(malloc(4 * n * sizeof(Value))); for (int64_t i = 0; i < n; i++) { b[i] = key.tag == T_NONE ? l->a[i] : call(key, 1, &l->a[i], NULL); b[n + i] = l->a[i]; }
  msort(b, b + n, b + 2 * n, b + 3 * n, n); memcpy(l->a, b + n, n * sizeof(Value)); free(b); if (r) rev(l);
}
DEF(object_init) { return NONE; }
DEF(exc_init) { dset(a[0].o->d, N_args, tuple(n - 1, a + 1)); return NONE; }
DEF(prop_setter) { Pair *p = NEW(Pair); p->a = a[0].pr->a; p->b = a[1]; return P(T_PROP, p); }
DEF(property) { NARG(1, 2); Pair *p = NEW(Pair); p->a = a[0]; if (n > 1) p->b = a[1]; return P(T_PROP, p); }
DEF(staticmethod) { NARG(1, 1); Pair *p = NEW(Pair); p->a = a[0]; return P(T_STATIC, p); }
DEF(classmethod) { NARG(1, 1); Pair *p = NEW(Pair); p->a = a[0]; return P(T_CLSM, p); }
DEF(print) {
  Value sep = kwpop(kw, N_sep, NONE), end = kwpop(kw, N_end, NONE), f = kwpop(kw, N_file, NONE); FILE *o = f.tag == T_FILE ? f.p : stdout;
  if (o != stdout) fflush(stdout);
  for (int i = 0; i < n; i++) { if (i) { if (sep.tag == T_STR) fwrite(sep.s->s, 1, sep.s->n, o); else fputc(' ', o); }
    if (a[i].tag == T_INT) fprintf(o, "%lld", (long long)a[i].i); else { Value s = str_(a[i]); fwrite(s.s->s, 1, s.s->n, o); } }
  if (end.tag == T_STR) fwrite(end.s->s, 1, end.s->n, o); else fputc('\n', o); if (kw && truthy(kwpop(kw, N_flush, B(0)))) fflush(o); return NONE;
}
DEF(input) { NARG(0, 1); if (n) { Value s = str_(a[0]); fwrite(s.s->s, 1, s.s->n, stdout); } fflush(stdout); SB b = {0}; int c; while ((c = getchar()) != EOF && c != '\n') { char ch = c; sbn(&b, &ch, 1); } if (c == EOF && !b.n) throw_(E_EOFError, "EOF when reading a line"); return sbdone(&b); }
DEF(len) { NARG(1, 1); return I(len_(a[0])); }
DEF(range) { NARG(1, 3); return n == 1 ? mkrange(0, toi(a[0]), 1) : mkrange(toi(a[0]), toi(a[1]), n > 2 ? toi(a[2]) : 1); }
DEF(str) { NARG(0, 1); return n ? str_(a[0]) : strn("", 0); }
DEF(repr) { NARG(1, 1); return repr_(a[0]); }
DEF(int) {
  NARG(0, 2); if (!n) return I(0); Value v = a[0];
  if (isint(v)) return I(v.i);
  if (v.tag == T_FLOAT) { if (isnan(v.f)) throw_(E_ValueError, "cannot convert float NaN to integer"); if (isinf(v.f)) throw_(E_OverflowError, "cannot convert float infinity to integer"); if (fabs(v.f) >= 9223372036854775808.0) ovf(); return I((int64_t)v.f); }
  if (v.tag == T_STR) { int base = n > 1 ? (int)toi(a[1]) : 10; char *s = zstr(v.s), *p = s, *q = s; while (isspace((unsigned char)*p)) p++; char *e = p + strlen(p); while (e > p && isspace((unsigned char)e[-1])) e--; *e = 0;
    int ok = *p && !isspace((unsigned char)*p); char *d = xalloc(strlen(p) + 1), *w = d; q = p; if (*q == '+' || *q == '-') *w++ = *q++;
    if (*q == '0' && ((base == 16 && (q[1] | 32) == 'x') || (base == 2 && (q[1] | 32) == 'b') || (base == 8 && (q[1] | 32) == 'o'))) q += 2;
    if (!isalnum((unsigned char)*q)) ok = 0; for (; *q; q++) { if (*q == '_' && isalnum((unsigned char)q[1])) continue; *w++ = *q; } char *end; long long r = strtoll(d, &end, base);
    if (!ok || *end) { Value rp = repr_(v); throw_(E_ValueError, "invalid literal for int() with base %d: %.*s", base, (int)rp.s->n, rp.s->s); }
    if (r == INT64_MAX || r == INT64_MIN) { char chkb[32]; snprintf(chkb, sizeof chkb, "%lld", r); if (base != 10 || strcmp(chkb, d + (*d == '+'))) ovf(); } return I(r); }
  Value r = dunder(v, N___int__, 0, NULL); if (r.tag) return r; throw_(E_TypeError, "int() argument must be a string, a bytes-like object or a real number, not '%s'", tname(v));
}
DEF(float) { NARG(0, 1); if (!n) return F(0); if (a[0].tag != T_STR) return F(tof(a[0])); char *s = zstr(a[0].s), *e; double d = strtod(s, &e); while (isspace((unsigned char)*e)) e++; if (*e || e == s || strpbrk(s, "xXpP(")) { Value r = repr_(a[0]); throw_(E_ValueError, "could not convert string to float: %.*s", (int)r.s->n, r.s->s); } return F(d); }
DEF(bool) { NARG(0, 1); return B(n && truthy(a[0])); }
DEF(list) { NARG(0, 1); List *l = newlist(0); if (n) extend(l, a[0]); return P(T_LIST, l); }
DEF(tuple) { NARG(0, 1); if (n && a[0].tag == T_TUPLE) return a[0]; List *l = newlist(0); if (n) extend(l, a[0]); return P(T_TUPLE, l); }
DEF(dict) { Dict *d = newdict(); if (n) dupdate(d, a[0]); if (kw) dupdate(d, P(T_DICT, kw)); return P(T_DICT, d); }
DEF(set) { NARG(0, 1); Dict *d = newdict(); if (n) { Iter *it = iter_(a[0]).it; Value x; while (iternext(it, &x)) dset(d, x, NONE); } return P(T_SET, d); }
DEF(NoneType) { return NONE; } DEF(function) { return NONE; } DEF(generator) { return NONE; } DEF(iterator) { return NONE; } DEF(builtin_function_or_method) { return NONE; } DEF(method) { return NONE; } DEF(module) { return NONE; } DEF(NotImplementedType) { return NONE; } DEF(super_) { return NONE; } DEF(TextIOWrapper) { return NONE; }
DEF(type) { NARG(1, 1); return typeobj(a[0]); }
static Value typeobj(Value v) {
  switch (v.tag) { case T_BOOL: return BV(bool); case T_INT: return BV(int); case T_FLOAT: return BV(float); case T_STR: return BV(str); case T_LIST: return BV(list); case T_TUPLE: return BV(tuple); case T_DICT: return BV(dict); case T_SET: return BV(set); case T_RANGE: return BV(range);
    case T_FN: return BV(function); case T_BUILTIN: return v.b->tag ? BV(type) : BV(builtin_function_or_method); case T_BOUND: return v.pr->mid ? BV(builtin_function_or_method) : BV(method); case T_CLASS: return BV(type); case T_OBJ: return P(T_CLASS, v.o->c); case T_ITER: return v.it->k == K_GEN ? BV(generator) : BV(iterator);
    case T_PROP: return BV(property); case T_STATIC: return BV(staticmethod); case T_CLSM: return BV(classmethod); case T_MODULE: return BV(module); case T_NOTIMPL: return BV(NotImplementedType); case T_SUPER: return BV(super_); case T_FILE: return BV(TextIOWrapper); } return BV(NoneType);
}
static const char *tname(Value v) { Value t = typeobj(v); return t.tag == T_CLASS ? t.c->name : t.b->name; }
static int inst(Value v, Value t) {
  if (t.tag == T_TUPLE) { for (int64_t i = 0; i < t.l->n; i++) if (inst(v, t.l->a[i])) return 1; return 0; }
  if (t.tag == T_CLASS) return t.c == E_object.c || (v.tag == T_OBJ && subclass(v.o->c, t.c));
  if (t.tag == T_NONE) return v.tag == T_NONE; if (t.tag != T_BUILTIN || !t.b->tag) throw_(E_TypeError, "isinstance() arg 2 must be a type or tuple of types");
  return typeobj(v).p == t.p || (t.b == &o_int && v.tag == T_BOOL);
}
DEF(isinstance) { NARG(2, 2); return B(inst(a[0], a[1])); }
DEF(issubclass) { NARG(2, 2); if (a[1].tag == T_TUPLE) { for (int64_t i = 0; i < a[1].l->n; i++) { Value t[2] = {a[0], a[1].l->a[i]}; if (b_issubclass(2, t, NULL).i) return B(1); } return B(0); } if (a[0].tag == T_CLASS && a[1].tag == T_CLASS) return B(subclass(a[0].c, a[1].c)); return B(a[0].p == a[1].p || a[1].p == E_object.p || (a[0].b == &o_bool && a[1].b == &o_int)); }
DEF(callable) { NARG(1, 1); return B(a[0].tag == T_FN || a[0].tag == T_BUILTIN || a[0].tag == T_BOUND || a[0].tag == T_CLASS || (a[0].tag == T_OBJ && cls_lookup(a[0].o->c, N___call__).tag)); }
DEF(id) { NARG(1, 1); return I((int64_t)a[0].i); }
DEF(hash) { NARG(1, 1); if (a[0].tag == T_INT || a[0].tag == T_BOOL) return I(a[0].i); if (a[0].tag == T_FLOAT && a[0].f == floor(a[0].f) && fabs(a[0].f) < 9e18) return I((int64_t)a[0].f); return I((int64_t)(hash(a[0]) >> 2)); }
DEF(getattr) { NARG(2, 3); if (a[1].tag != T_STR) throw_(E_TypeError, "attribute name must be string"); if (n < 3) return getattr_(a[0], a[1]); Value v = find_attr(a[0], a[1]); return v.tag ? v : a[2]; }
DEF(hasattr) { NARG(2, 2); return B(find_attr(a[0], a[1]).tag); }
DEF(setattr) { NARG(3, 3); setattr_(a[0], a[1], a[2]); return NONE; }
DEF(iter) { NARG(1, 1); return iter_(a[0]); }
DEF(next) { NARG(1, 2); Value it = a[0], r; if (it.tag == T_OBJ) it = mkiter(K_OBJ, it); if (it.tag != T_ITER) throw_(E_TypeError, "'%s' object is not an iterator", tname(it)); if (iternext(it.it, &r)) return r; if (n > 1) return a[1];
  Value e = newobj(E_StopIteration.c); Value rv = it.it->k == K_GEN ? it.it->g->ret : NONE; dset(e.o->d, N_args, tuple(rv.tag != T_NONE, &rv)); raise_(e); }
static Value subs(int k, Value f, int n, Value *a) { Value v = mkiter(k, NONE); v.it->f = f; v.it->ns = n; v.it->sub = xalloc((n + 1) * sizeof(Iter *)); for (int i = 0; i < n; i++) v.it->sub[i] = iter_(a[i]).it; return v; }
DEF(enumerate) { if (n < 1 || n > 2) throw_(E_TypeError, "enumerate() expected 1 or 2 arguments"); Value v = subs(K_ENUM, NONE, 1, a); v.it->i = n > 1 ? toi(a[1]) : toi(kwpop(kw, N_start, I(0))); return v; }
DEF(zip) { if (kw && truthy(kwpop(kw, N_strict, B(0)))) throw_(E_NotImplementedError, "zip(strict=True)"); return subs(K_ZIP, NONE, n, a); }
DEF(map) { NARG(2, 99); return subs(K_MAP, a[0], n - 1, a + 1); }
DEF(filter) { NARG(2, 2); return subs(K_FILTER, a[0], 1, a + 1); }
DEF(reversed) { NARG(1, 1); Value r = dunder(a[0], N___reversed__, 0, NULL); if (r.tag) return iter_(r); Value v = mkiter(K_REV, a[0].tag == T_LIST ? a[0] : P(T_LIST, tolist(a[0]))); v.it->i = v.it->a.l->n; return v; }
DEF(sorted) { if (n != 1) throw_(E_TypeError, "sorted expected 1 argument, got %d", n); List *l = newlist(0); extend(l, a[0]); sortlist(l, kw); return P(T_LIST, l); }
DEF(sum) { if (n < 1 || n > 2) throw_(E_TypeError, "sum() expected 1 or 2 arguments"); Value s = n > 1 ? a[1] : kwpop(kw, N_start, I(0)), x; Iter *it = iter_(a[0]).it;
  double c = 0; int fl = 0; /* compensated float summation, as CPython 3.12+ does */
  while (iternext(it, &x)) { if (s.tag == T_FLOAT && isnum(x)) { double y = tof(x), t = s.f + y; if (x.tag == T_FLOAT) { if (fabs(s.f) >= fabs(y)) c += (s.f - t) + y; else c += (y - t) + s.f; } s.f = t; fl = 1; } else { if (fl && isfinite(c)) { s.f += c; c = 0; fl = 0; } s = op_add(s, x); } }
  if (fl && isfinite(c)) s.f += c; return s; }
static Value minmax(int op, const char *nm, int n, Value *a, Dict *kw) {
  Value key = kwpop(kw, N_key, NONE), best = UNBOUND, bk = NONE, x; if (!n) throw_(E_TypeError, "%s expected at least 1 argument, got 0", nm); Iter *it = iter_(n == 1 ? a[0] : tuple(n, a)).it;
  while (iternext(it, &x)) { Value k = key.tag == T_NONE ? x : call(key, 1, &x, NULL); if (!best.tag || truthy(rich(op, k, bk))) { best = x; bk = k; } }
  if (!best.tag) { best = kwpop(kw, N_default, UNBOUND); if (!best.tag) throw_(E_ValueError, "%s() iterable argument is empty", nm); } return best;
}
DEF(min) { return minmax(0, "min", n, a, kw); }
DEF(max) { return minmax(2, "max", n, a, kw); }
DEF(any) { NARG(1, 1); Iter *it = iter_(a[0]).it; Value x; while (iternext(it, &x)) if (truthy(x)) return B(1); return B(0); }
DEF(all) { NARG(1, 1); Iter *it = iter_(a[0]).it; Value x; while (iternext(it, &x)) if (!truthy(x)) return B(0); return B(1); }
DEF(abs) { NARG(1, 1); if (isint(a[0])) return a[0].i < 0 ? op_neg(a[0]) : I(a[0].i); if (a[0].tag == T_FLOAT) return F(fabs(a[0].f)); Value r = dunder(a[0], N___abs__, 0, NULL); if (r.tag) return r; throw_(E_TypeError, "bad operand type for abs(): '%s'", tname(a[0])); }
DEF(round) { NARG(1, 2); if (n == 1 || a[1].tag == T_NONE) { if (isint(a[0])) return I(a[0].i); Value r = F(nearbyint(tof(a[0]))); return b_int(1, &r, NULL); } int64_t d = toi(a[1]);
  if (isint(a[0])) { if (d >= 0) return I(a[0].i); if (d < -18) return I(0); int64_t p = 1; while (d++) p *= 10; int64_t q = op_floordiv(a[0], I(p)).i, r = a[0].i - q * p; if (2 * r > p || (2 * r == p && q & 1)) q++; return I(q * p); }
  double f = tof(a[0]); if (!isfinite(f)) return F(f); if (d < 0) { double p = pow(10, -d); return F(nearbyint(f / p) * p); } if (d > 300) return F(f); char t[700]; snprintf(t, sizeof t, "%.*f", (int)d, f); return F(strtod(t, NULL)); }
DEF(divmod) { NARG(2, 2); Value t[2] = {op_floordiv(a[0], a[1]), op_mod(a[0], a[1])}; return tuple(2, t); }
DEF(pow) { NARG(2, 3); if (n == 2) return op_pow(a[0], a[1]); int64_t m = toi(a[2]), e = toi(a[1]); if (!m) throw_(E_ValueError, "pow() 3rd argument cannot be 0"); if (e < 0 || m < 0) throw_(E_NotImplementedError, "py2c: pow() with negative exponent or modulus"); __int128 b = toi(op_mod(a[0], a[2])), r = 1 % m; while (e) { if (e & 1) r = r * b % m; b = b * b % m; e >>= 1; } return I((int64_t)r); }
DEF(chr) { NARG(1, 1); int64_t c = toi(a[0]); if (c < 0 || c > 0x10FFFF) throw_(E_ValueError, "chr() arg not in range(0x110000)"); char t[4]; int k; if (c < 128) { t[0] = c; k = 1; } else if (c < 2048) { t[0] = 192 | c >> 6; t[1] = 128 | (c & 63); k = 2; } else if (c < 65536) { t[0] = 224 | c >> 12; t[1] = 128 | (c >> 6 & 63); t[2] = 128 | (c & 63); k = 3; } else { t[0] = 240 | c >> 18; t[1] = 128 | (c >> 12 & 63); t[2] = 128 | (c >> 6 & 63); t[3] = 128 | (c & 63); k = 4; } return strn(t, k); }
DEF(ord) { NARG(1, 1); if (a[0].tag != T_STR || a[0].s->cp != 1) throw_(E_TypeError, "ord() expected a character"); unsigned char *s = (unsigned char *)a[0].s->s; if (*s < 128) return I(*s); int64_t c = *s < 224 ? *s & 31 : *s < 240 ? *s & 15 : *s & 7; for (int64_t i = 1; i < a[0].s->n; i++) c = c << 6 | (s[i] & 63); return I(c); }
DEF(hex) { NARG(1, 1); return format_(I(toi(a[0])), cstr("#x")); }
DEF(oct) { NARG(1, 1); return format_(I(toi(a[0])), cstr("#o")); }
DEF(bin) { NARG(1, 1); return format_(I(toi(a[0])), cstr("#b")); }
DEF(format) { NARG(1, 2); return format_(a[0], n > 1 ? a[1] : strn("", 0)); }

/* modules: DEF(math_x) appears as math.x */
#define M1(nm, ex) DEF(math_##nm) { NARG(1, 1); double x = tof(a[0]); return F(ex); }
M1(sin, sin(x)) M1(cos, cos(x)) M1(tan, tan(x)) M1(atan, atan(x)) M1(exp, exp(x)) M1(fabs, fabs(x)) M1(sinh, sinh(x)) M1(cosh, cosh(x)) M1(tanh, tanh(x)) M1(degrees, x * (180 / M_PI)) M1(radians, x * (M_PI / 180))
static double dom(int ok, double r) { if (!ok) throw_(E_ValueError, "math domain error"); return r; }
M1(sqrt, dom(!(x < 0), sqrt(x))) M1(asin, dom(!(fabs(x) > 1), asin(x))) M1(acos, dom(!(fabs(x) > 1), acos(x))) M1(log2, dom(!(x <= 0), log2(x))) M1(log10, dom(!(x <= 0), log10(x)))
DEF(math_log) { NARG(1, 2); double x = tof(a[0]); dom(!(x <= 0), 0); return F(n > 1 ? log(x) / log(tof(a[1])) : log(x)); }
DEF(math_atan2) { NARG(2, 2); return F(atan2(tof(a[0]), tof(a[1]))); }
DEF(math_pow) { NARG(2, 2); return F(pow(tof(a[0]), tof(a[1]))); }
DEF(math_fmod) { NARG(2, 2); return F(fmod(tof(a[0]), tof(a[1]))); }
DEF(math_hypot) { double s = 0; for (int i = 0; i < n; i++) s = hypot(s, tof(a[i])); return F(s); }
DEF(math_floor) { NARG(1, 1); if (isint(a[0])) return I(a[0].i); Value v = F(floor(tof(a[0]))); return b_int(1, &v, NULL); }
DEF(math_ceil) { NARG(1, 1); if (isint(a[0])) return I(a[0].i); Value v = F(ceil(tof(a[0]))); return b_int(1, &v, NULL); }
DEF(math_trunc) { NARG(1, 1); return b_int(1, a, NULL); }
DEF(math_isnan) { NARG(1, 1); return B(isnan(tof(a[0]))); }
DEF(math_isinf) { NARG(1, 1); return B(isinf(tof(a[0]))); }
DEF(math_isclose) { NARG(2, 2); double x = tof(a[0]), y = tof(a[1]); return B(x == y || fabs(x - y) <= 1e-9 * fmax(fabs(x), fabs(y))); }
DEF(math_gcd) { int64_t g = 0; for (int i = 0; i < n; i++) { int64_t x = llabs(toi(a[i])); while (x) { int64_t t = g % x; g = x; x = t; } } return I(g); }
DEF(math_factorial) { NARG(1, 1); int64_t k = toi(a[0]); if (k < 0) throw_(E_ValueError, "factorial() not defined for negative values"); Value r = I(1); for (int64_t i = 2; i <= k; i++) r = op_mul(r, I(i)); return r; }
DEF(math_comb) { NARG(2, 2); int64_t x = toi(a[0]), k = toi(a[1]); if (k > x) return I(0); if (k > x - k) k = x - k; __int128 r = 1; for (int64_t i = 1; i <= k; i++) { r = r * (x - k + i) / i; if (r > INT64_MAX) ovf(); } return I((int64_t)r); }
DEF(math_isqrt) { NARG(1, 1); int64_t x = toi(a[0]); dom(x >= 0, 0); int64_t r = (int64_t)sqrt((double)x); while (r > 3037000499LL || r * r > x) r--; while (r < 3037000499LL && (r + 1) * (r + 1) <= x) r++; return I(r); }
DEF(math_prod) { NARG(1, 1); Value r = I(1), x; Iter *it = iter_(a[0]).it; while (iternext(it, &x)) r = op_mul(r, x); return r; }
DEF(time_time) { return F(now(1)); }
DEF(time_perf_counter) { return F(now(0)); }
DEF(time_sleep) { NARG(1, 1); fflush(stdout); nap(tof(a[0])); return NONE; }
DEF(sys_exit) { NARG(0, 1); raise_(call(E_SystemExit, n, a, NULL)); }
DEF(sys_setrecursionlimit) { return NONE; }
static Value sys_argv(void) { List *l = newlist(0); for (int i = 0; i < ARGC; i++) push(l, i ? cstr(ARGV[i]) : cstr(SRCNAME)); return P(T_LIST, l); }
static Value mkmodule(void) { Pair *p = NEW(Pair); p->a = P(T_DICT, newdict()); return P(T_MODULE, p); }

/* ---------- methods of built-in types ---------- */
static int inset(char c, Str *set) { return set ? memchr(set->s, c, set->n) != NULL : isspace((unsigned char)c) != 0; }
static Str *needstr(Value v) { if (v.tag != T_STR) throw_(E_TypeError, "expected str, got %s", tname(v)); return v.s; }
static int64_t sfind(Str *s, Str *t, int64_t from, int64_t to, int last) { /* byte offsets */
  if (to > s->n) to = s->n; int64_t r = -1; for (int64_t i = from; i + t->n <= to;) { char *p = t->n ? memmem(s->s + i, to - i, t->s, t->n) : s->s + i; if (!p) break; r = p - s->s; if (!last) break; i = r + 1; } return r;
}
static Value strformat(Str *s, int n, Value *a, Dict *kw) {
  SB b = {0}; int autoi = 0;
  for (int64_t i = 0; i < s->n; i++) { char c = s->s[i];
    if (c == '}') { if (i + 1 < s->n && s->s[i + 1] == '}') i++; else throw_(E_ValueError, "Single '}' encountered in format string"); }
    if (c != '{') { sbn(&b, &c, 1); continue; } if (i + 1 < s->n && s->s[i + 1] == '{') { i++; sbn(&b, "{", 1); continue; }
    int64_t j = i + 1; int depth = 1; for (; j < s->n; j++) { if (s->s[j] == '{') depth++; else if (s->s[j] == '}' && !--depth) break; } if (j >= s->n) throw_(E_ValueError, "expected '}' before end of string");
    int64_t k = i + 1; while (k < j && s->s[k] != ':' && s->s[k] != '!') k++; int64_t ne = i + 1; while (ne < k && s->s[ne] != '.' && s->s[ne] != '[') ne++;
    Value v; if (ne == i + 1 || isdigit((unsigned char)s->s[i + 1])) { int64_t ix = ne == i + 1 ? autoi++ : atoi(s->s + i + 1); if (ix >= n) throw_(E_IndexError, "Replacement index %d out of range for positional args tuple", (int)ix); v = a[ix]; } else { Value key = strn(s->s + i + 1, ne - i - 1); v = dget(kw, key); if (!v.tag) throwv(E_KeyError, key); }
    while (ne < k) { int64_t q = ne + 1; if (s->s[ne] == '.') { while (q < k && s->s[q] != '.' && s->s[q] != '[') q++; v = getattr_(v, strn(s->s + ne + 1, q - ne - 1)); ne = q; } else { while (q < k && s->s[q] != ']') q++; Value kk = strn(s->s + ne + 1, q - ne - 1); if (isdigit((unsigned char)s->s[ne + 1])) kk = b_int(1, &kk, NULL); v = getitem(v, kk); ne = q + 1; } }
    if (k < j && s->s[k] == '!') { v = s->s[k + 1] == 'r' ? repr_(v) : str_(v); k += 2; }
    Value spec = k < j && s->s[k] == ':' ? strn(s->s + k + 1, j - k - 1) : strn("", 0); if (memchr(spec.s->s, '{', spec.s->n)) throw_(E_NotImplementedError, "py2c: nested fields in str.format specs"); sbv(&b, format_(v, spec)); i = j; }
  return sbdone(&b);
}
static Value pad(Str *s, int64_t w, Value f, int64_t left, int64_t right) { SB b = {0}; while (left-- > 0) sbv(&b, f); sbn(&b, s->s, s->n); while (right-- > 0) sbv(&b, f); return sbdone(&b); }
static Value smethod(Str *s, int mid, int n, Value *a, Dict *kw) {
#define ARGS(lo, hi) do { if (n < (lo) || n > (hi)) throw_(E_TypeError, "%s() got %d argument%s, expected %d to %d", MNAME[mid], n, n == 1 ? "" : "s", lo, hi); } while (0)
  switch (mid) {
    case M_upper: case M_lower: case M_swapcase: case M_title: case M_capitalize: { ARGS(0, 0); char *r = xalloc(s->n + 1); int start = 1; for (int64_t i = 0; i < s->n; i++) { unsigned char c = s->s[i]; if (c < 128) c = mid == M_upper ? toupper(c) : mid == M_lower ? tolower(c) : mid == M_swapcase ? (isupper(c) ? tolower(c) : toupper(c)) : start ? toupper(c) : tolower(c); r[i] = c; start = mid == M_title && !isalpha(c) && c < 128; } return str_own(r, s->n); }
    case M_strip: case M_lstrip: case M_rstrip: { ARGS(0, 1); Str *t = n && a[0].tag != T_NONE ? needstr(a[0]) : NULL; int64_t i = 0, j = s->n; if (mid != M_rstrip) while (i < j && inset(s->s[i], t)) i++; if (mid != M_lstrip) while (j > i && inset(s->s[j - 1], t)) j--; return strn(s->s + i, j - i); }
    case M_split: { ARGS(0, 2); List *l = newlist(0); int64_t mx = n > 1 ? toi(a[1]) : toi(kwpop(kw, N_maxsplit, I(-1))); if (mx < 0) mx = INT64_MAX;
      Value sepv = n ? a[0] : kwpop(kw, N_sep, NONE); if (sepv.tag == T_NONE) { int64_t i = 0; for (;;) { while (i < s->n && isspace((unsigned char)s->s[i])) i++; if (i >= s->n) break; int64_t j = i; if (mx-- <= 0) { j = s->n; while (isspace((unsigned char)s->s[j - 1])) j--; push(l, strn(s->s + i, j - i)); break; } while (j < s->n && !isspace((unsigned char)s->s[j])) j++; push(l, strn(s->s + i, j - i)); i = j; } }
      else { Str *t = needstr(sepv); if (!t->n) throw_(E_ValueError, "empty separator"); int64_t i = 0, j; while (mx-- > 0 && (j = sfind(s, t, i, s->n, 0)) >= 0) { push(l, strn(s->s + i, j - i)); i = j + t->n; } push(l, strn(s->s + i, s->n - i)); } return P(T_LIST, l); }
    case M_splitlines: { ARGS(0, 0); List *l = newlist(0); int64_t i = 0; while (i < s->n) { int64_t j = i; while (j < s->n && s->s[j] != '\n' && s->s[j] != '\r') j++; push(l, strn(s->s + i, j - i)); if (j + 1 < s->n && s->s[j] == '\r' && s->s[j + 1] == '\n') j++; i = j + 1; } return P(T_LIST, l); }
    case M_join: { ARGS(1, 1); List *l = tolist(a[0]); SB b = {0}; for (int64_t i = 0; i < l->n; i++) { if (l->a[i].tag != T_STR) { free(b.s); throw_(E_TypeError, "sequence item %ld: expected str instance, %s found", (long)i, tname(l->a[i])); } if (i) sbn(&b, s->s, s->n); sbv(&b, l->a[i]); } return sbdone(&b); }
    case M_replace: { ARGS(2, 3); Str *x = needstr(a[0]), *y = needstr(a[1]); int64_t mx = n > 2 ? toi(a[2]) : -1; if (mx < 0) mx = INT64_MAX; SB b = {0}; int64_t i = 0, j;
      if (!x->n) { Iter *it = iter_(P(T_STR, s)).it; Value c; while (mx-- > 0) { sbn(&b, y->s, y->n); if (!iternext(it, &c)) { return sbdone(&b); } sbv(&b, c); } sbn(&b, s->s + it->i, s->n - it->i); return sbdone(&b); }
      while (mx-- > 0 && (j = sfind(s, x, i, s->n, 0)) >= 0) { sbn(&b, s->s + i, j - i); sbn(&b, y->s, y->n); i = j + x->n; } sbn(&b, s->s + i, s->n - i); return sbdone(&b); }
    case M_startswith: case M_endswith: { ARGS(1, 1); if (a[0].tag == T_TUPLE) { for (int64_t i = 0; i < a[0].l->n; i++) if (smethod(s, mid, 1, &a[0].l->a[i], NULL).i) return B(1); return B(0); } Str *t = needstr(a[0]); return B(t->n <= s->n && !memcmp(mid == M_startswith ? s->s : s->s + s->n - t->n, t->s, t->n)); }
    case M_removeprefix: { ARGS(1, 1); Str *t = needstr(a[0]); return t->n <= s->n && !memcmp(s->s, t->s, t->n) ? strn(s->s + t->n, s->n - t->n) : P(T_STR, s); }
    case M_removesuffix: { ARGS(1, 1); Str *t = needstr(a[0]); return t->n <= s->n && !memcmp(s->s + s->n - t->n, t->s, t->n) ? strn(s->s, s->n - t->n) : P(T_STR, s); }
    case M_find: case M_rfind: case M_index: case M_count: { ARGS(1, 3); int64_t x, y, st; slice_fix(s->cp, n > 1 ? a[1] : NONE, n > 2 ? a[2] : NONE, NONE, &x, &y, &st); x = cpoff(s, x); y = cpoff(s, y); Str *t = needstr(a[0]);
      if (mid == M_count) { if (!t->n) return I(cpcount(s->s + x, y - x) + 1); int64_t c = 0, j; while ((j = sfind(s, t, x, y, 0)) >= 0) { c++; x = j + t->n; } return I(c); }
      int64_t r = sfind(s, t, x, y, mid == M_rfind); if (r < 0) { if (mid == M_index) throw_(E_ValueError, "substring not found"); return I(-1); } return I(cpcount(s->s, r)); }
    case M_partition: { ARGS(1, 1); Str *t = needstr(a[0]); int64_t j = sfind(s, t, 0, s->n, 0); Value r[3] = {P(T_STR, s), strn("", 0), strn("", 0)}; if (j >= 0) { r[0] = strn(s->s, j); r[1] = a[0]; r[2] = strn(s->s + j + t->n, s->n - j - t->n); } return tuple(3, r); }
    case M_isdigit: case M_isalpha: case M_isalnum: case M_isspace: { ARGS(0, 0); for (int64_t i = 0; i < s->n; i++) { unsigned char c = s->s[i]; if (!(mid == M_isdigit ? isdigit(c) : mid == M_isspace ? isspace(c) : c > 127 || (mid == M_isalpha ? isalpha(c) : isalnum(c)))) return B(0); } return B(s->n > 0); }
    case M_isupper: case M_islower: { ARGS(0, 0); int any = 0; for (int64_t i = 0; i < s->n; i++) { unsigned char c = s->s[i]; if (mid == M_isupper ? islower(c) : isupper(c)) return B(0); any |= isalpha(c); } return B(any); }
    case M_zfill: { ARGS(1, 1); int64_t w = toi(a[0]) - s->cp; int sg = s->n && (*s->s == '-' || *s->s == '+'); SB b = {0}; if (sg) sbn(&b, s->s, 1); while (w-- > 0) sbs(&b, "0"); sbn(&b, s->s + sg, s->n - sg); return sbdone(&b); }
    case M_ljust: case M_rjust: case M_center: { ARGS(1, 2); int64_t w = toi(a[0]), d = w - s->cp; Value f = n > 1 ? a[1] : CH[' ']; needstr(f); if (d <= 0) return P(T_STR, s); if (mid == M_ljust) return pad(s, w, f, 0, d); if (mid == M_rjust) return pad(s, w, f, d, 0); int64_t l = d / 2 + (d & w & 1); return pad(s, w, f, l, d - l); }
    case M_format: return strformat(s, n, a, kw);
  } return NONE;
}
static Value bmethod(Value o, int mid, int n, Value *a, Dict *kw) {
  if (kw && mid != M_sort && mid != M_format && mid != M_split && !(mid == M_update && o.tag == T_DICT)) throw_(E_TypeError, "%s.%s() takes no keyword arguments", tname(o), MNAME[mid]);
  if (o.tag == T_STR) return smethod(o.s, mid, n, a, kw);
  if (o.tag == T_LIST || o.tag == T_TUPLE) { List *l = o.l;
    switch (mid) {
      case M_append: ARGS(1, 1); push(l, a[0]); return NONE;
      case M_extend: ARGS(1, 1); extend(l, a[0]); return NONE;
      case M_insert: { ARGS(2, 2); int64_t i = toi(a[0]); if (i < 0) i += l->n; if (i < 0) i = 0; if (i > l->n) i = l->n; push(l, NONE); memmove(l->a + i + 1, l->a + i, (l->n - 1 - i) * sizeof(Value)); l->a[i] = a[1]; return NONE; }
      case M_pop: { ARGS(0, 1); if (!l->n) throw_(E_IndexError, "pop from empty list"); if (!n) return l->a[--l->n]; int64_t i = toi(a[0]); if (i < 0) i += l->n; if (i < 0 || i >= l->n) throw_(E_IndexError, "pop index out of range"); Value v = l->a[i]; delitem(o, I(i)); return v; }
      case M_remove: case M_index: { ARGS(1, 2); int64_t st = n > 1 ? toi(a[1]) : 0; if (st < 0) st = st + l->n < 0 ? 0 : st + l->n; for (int64_t i = st; i < l->n; i++) if (eq(l->a[i], a[0])) { if (mid == M_index) return I(i); delitem(o, I(i)); return NONE; }
        if (mid == M_remove) throw_(E_ValueError, "list.remove(x): x not in list"); if (o.tag == T_TUPLE) throw_(E_ValueError, "tuple.index(x): x not in tuple"); Value r = repr_(a[0]); throw_(E_ValueError, "%.*s is not in list", (int)r.s->n, r.s->s); }
      case M_clear: l->n = 0; return NONE;
      case M_count: { ARGS(1, 1); int64_t c = 0; for (int64_t i = 0; i < l->n; i++) c += eq(l->a[i], a[0]); return I(c); }
      case M_sort: ARGS(0, 0); sortlist(l, kw); return NONE;
      case M_reverse: rev(l); return NONE;
      case M_copy: return list(l->n, l->a);
    } }
  if (o.tag == T_DICT) { Dict *d = o.d;
    switch (mid) {
      case M_get: { ARGS(1, 2); Value v = dget(d, a[0]); return v.tag ? v : n > 1 ? a[1] : NONE; }
      case M_keys: case M_values: case M_items: { ARGS(0, 0); List *l = newlist(d->n); DEACH(d, i) push(l, mid == M_keys ? d->e[i].k : mid == M_values ? d->e[i].v : tuple(2, (Value[]){d->e[i].k, d->e[i].v})); return P(T_LIST, l); }
      case M_pop: { ARGS(1, 2); Value v = ddel(d, a[0]); if (v.tag) return v; if (n > 1) return a[1]; throwv(E_KeyError, a[0]); }
      case M_popitem: { for (int64_t i = d->used - 1; i >= 0; i--) if (d->e[i].k.tag) { Value t = tuple(2, (Value[]){d->e[i].k, d->e[i].v}); ddel(d, d->e[i].k); return t; } throw_(E_KeyError, "popitem(): dictionary is empty"); }
      case M_setdefault: { ARGS(1, 2); Value v = dget(d, a[0]); if (v.tag) return v; v = n > 1 ? a[1] : NONE; dset(d, a[0], v); return v; }
      case M_update: ARGS(0, 1); if (n) dupdate(d, a[0]); if (kw) dupdate(d, P(T_DICT, kw)); return NONE;
      case M_clear: dclear(d); return NONE; case M_copy: return P(T_DICT, dcopy(d));
    } }
  if (o.tag == T_SET) { Dict *d = o.d;
    switch (mid) {
      case M_add: ARGS(1, 1); dset(d, a[0], NONE); return NONE;
      case M_remove: ARGS(1, 1); if (!ddel(d, a[0]).tag) throwv(E_KeyError, a[0]); return NONE;
      case M_discard: ARGS(1, 1); ddel(d, a[0]); return NONE;
      case M_pop: DEACH(d, i) { Value k = d->e[i].k; ddel(d, k); return k; } throw_(E_KeyError, "pop from an empty set");
      case M_clear: dclear(d); return NONE; case M_copy: return P(T_SET, dcopy(d));
      case M_union: { Value r = P(T_SET, dcopy(d)); for (int i = 0; i < n; i++) r = setop(OR, r.d, toset(a[i])); return r; }
      case M_intersection: { Value r = P(T_SET, dcopy(d)); for (int i = 0; i < n; i++) r = setop(AND, r.d, toset(a[i])); return r; }
      case M_difference: { Value r = P(T_SET, dcopy(d)); for (int i = 0; i < n; i++) r = setop(SUB, r.d, toset(a[i])); return r; }
      case M_symmetric_difference: ARGS(1, 1); return setop(XOR, d, toset(a[0]));
      case M_issubset: ARGS(1, 1); return B(subset(d, toset(a[0]))); case M_issuperset: ARGS(1, 1); return B(subset(toset(a[0]), d));
      case M_isdisjoint: ARGS(1, 1); return B(!setop(AND, d, toset(a[0])).d->n);
      case M_update: for (int i = 0; i < n; i++) { Dict *s = toset(a[i]); DEACH(s, j) dset(d, s->e[j].k, NONE); } return NONE;
    } }
  if (mid == M_send && o.it->k == K_GEN) { ARGS(1, 1); if (o.it->g->state == 0 && a[0].tag != T_NONE) throw_(E_TypeError, "can't send non-None value to a just-started generator"); o.it->g->sent = a[0]; return b_next(1, &o, NULL); }
  if (mid == M_is_integer) return B(isfinite(o.f) && o.f == floor(o.f));
  if (mid == M_bit_length) { uint64_t u = o.i < 0 ? 0 - (uint64_t)o.i : o.i; int c = 0; while (u) { c++; u >>= 1; } return I(c); }
  throw_(E_AttributeError, "'%s' object has no attribute '%s'", tname(o), MNAME[mid]);
}

/* ---------- start-up ---------- */
static void rt_init(int argc, char **argv) {
  ARGC = argc; ARGV = argv; 
#ifdef _WIN32
  ULONG_PTR lo, hi; GetCurrentThreadStackLimits(&lo, &hi); SLIM = (char *)lo + (hi - lo) / 8 + 65536;
  ConvertThreadToFiber(NULL); SetConsoleOutputCP(CP_UTF8); SetConsoleCP(CP_UTF8);
#else
  struct rlimit rl; size_t sz = 8u << 20;
  if (!getrlimit(RLIMIT_STACK, &rl)) sz = rl.rlim_cur == RLIM_INFINITY || rl.rlim_cur > (64u << 20) ? 64u << 20 : rl.rlim_cur;
  SLIM = (char *)__builtin_frame_address(0) - sz + sz / 8 + 65536;
#endif
  for (int i = 0; i < 128; i++) { char c = i; char *p = xalloc(2); p[0] = c; Value v = str_own(p, 1); CH[i] = v; }
  INTERN = newdict();
#define X(n) N_##n = intern(#n, sizeof(#n) - 1);
  NAMES(X)
#undef X
  for (int i = 0; i < 13; i++) for (int j = 0; j < 3; j++) { char t[32]; int k = snprintf(t, sizeof t, "__%s%s__", j == 1 ? "r" : j == 2 ? "i" : "", BNAME[i]); BDUN[i][j] = intern(t, k); }
  E_object = mkclass("object", 0, NULL); o_object_init.method = o_exc_init.method = 1; cls_set(E_object, N___init__, BV(object_init));
#define X(n, b) E_##n = mkclass(#n, 1, &E_##b); E_##n.c->isexc = 1;
  EXCS(X)
#undef X
  cls_set(E_BaseException, N___init__, BV(exc_init));
  Builtin *types[] = {&o_int, &o_float, &o_str, &o_bool, &o_list, &o_tuple, &o_dict, &o_set, &o_range, &o_type, &o_NoneType, &o_function, &o_generator, &o_property, &o_enumerate, &o_zip, &o_map, &o_filter, &o_iterator, &o_method, &o_module, &o_builtin_function_or_method};
  for (size_t i = 0; i < sizeof types / sizeof *types; i++) types[i]->tag = 1;
}
/* ===== end of runtime; compiled program follows ===== */
'''

if __name__ == "__main__":
    main()
