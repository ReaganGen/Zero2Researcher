"""Week 7 self-checks. Usage: from zero2researcher.checks import week07 as ck; ck.value_add(Value)

This week's exercise is "implement a class": pass in your Value class itself (the class name, no parentheses),
e.g. ck.value_mul(Value). The check builds a small expression with your class, calls backward(),
and compares every gradient with the reference implementation. Numeric checks take the number you computed.

The reference implementation is copied from Andrej Karpathy's micrograd (MIT License, (c) 2020 Andrej Karpathy,
https://github.com/karpathy/micrograd ), with the tanh and exp that the course uses added.
"""
import math
import random

from . import report, close, safe_call
from .. import tr


# ---------- reference implementation (micrograd engine.py + tanh/exp) ----------
class _Value:
    """Scalar autodiff node (reference answer, same structure as micrograd's engine.py)."""

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, _Value) else _Value(other)
        out = _Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, _Value) else _Value(other)
        out = _Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), tr("指数只支持 int/float", "only int/float exponents are supported")
        out = _Value(self.data ** other, (self,), f"**{other}")

        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = _Value(0.0 if self.data < 0 else self.data, (self,), "ReLU")

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = _Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = _Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1

    def __rtruediv__(self, other):
        return other * self ** -1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"


# ---------- reference implementation (micrograd nn.py structure, with the course's tanh activation) ----------
class _Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class _Neuron(_Module):
    def __init__(self, nin, nonlin=True):
        self.w = [_Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = _Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class _Layer(_Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [_Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class _MLP(_Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [_Layer(sz[i], sz[i + 1], nonlin=(i != len(nouts) - 1))
                       for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# ---------- shared: build an expression with the learner's class and compare with the reference ----------
def _run_expr(name, Value, build, inputs, hint):
    ref_xs = [_Value(v) for v in inputs]
    ref_out = build(*ref_xs)
    ref_out.backward()
    try:
        xs = [Value(v) for v in inputs]
        out = build(*xs)
        out.backward()
    except NotImplementedError:
        return report(name, False, tr("还有方法没有实现（仍是 NotImplementedError）",
                                      "some methods are not implemented yet (they still raise NotImplementedError)"))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"运行时出错 {type(e).__name__}: {e}", f"error while running: {type(e).__name__}: {e}"), hint)
    try:
        out_data, grads = float(out.data), [float(x.grad) for x in xs]
    except (TypeError, ValueError, AttributeError):
        return report(name, False, tr("data 或 grad 不是数——检查每个运算是否返回新的 Value 节点",
                                      "data or grad is not a number: check that every operation returns a new Value node"), hint)
    if not close(out_data, ref_out.data):
        return report(name, False, tr(f"前向值期望 {ref_out.data:.6f}，实际 {out_data}",
                                      f"expected forward value {ref_out.data:.6f}, got {out_data}"),
                      tr("先别管梯度：逐步 print 每个中间节点的 data",
                         "forget the gradients for now: print the data of every intermediate node, step by step"))
    for i, (g, ref_x) in enumerate(zip(grads, ref_xs), start=1):
        if not close(g, ref_x.grad):
            return report(name, False,
                          tr(f"第 {i} 个输入的梯度期望 {ref_x.grad:.6f}，实际 {g}",
                             f"expected gradient {ref_x.grad:.6f} for input {i}, got {g}"), hint)
    return report(name, True)


# ---------- lecture / homework: the operations of Value ----------
# Every operation with a new derivative (mul / tanh / pow / relu / exp) sits in the **middle** of the expression:
# it is multiplied afterwards by a number other than 1, so the out.grad it receives is not 1, and an implementation
# that "forgot to multiply by out.grad in _backward" computes a wrong gradient and gets caught.
# value_add is the exception: it uses only addition, so a broken __mul__ cannot drag down the addition check
# (the local derivative of addition is always 1).
# Hints explain the principle and never give the code line itself (homework A tests exactly these lines).
def _chain():
    return tr("链式法则：局部导数还要再乘下游传回来的梯度 out.grad，并用 += 累加",
              "Chain rule: multiply the local derivative by the gradient out.grad passed back from downstream, "
              "and accumulate with +=")


def value_add(Value):
    return _run_expr(tr("__add__ 的梯度", "Gradient of __add__"), Value,
                     lambda a, b: (a + b) + (a + 1.0), [2.0, -3.0],
                     tr("加法的局部导数是 1：两个输入各自原样收到 out.grad（用 += 累加）；"
                        "遇到 int/float 要先包成 Value；同一节点用两次时梯度必须累加",
                        "the local derivative of addition is 1: each input receives out.grad unchanged "
                        "(accumulate with +=); wrap an int/float in a Value first; when the same node is used "
                        "twice, its gradients must add up"))


def value_mul(Value):
    return _run_expr(tr("__mul__ 的梯度", "Gradient of __mul__"), Value,
                     lambda a, b: (a * b + a * a) * 3.0, [2.0, -3.0],
                     tr("乘法的局部导数是\"另一个因子的值\"：a 的梯度看 b 的 data，b 的梯度看 a 的 data。",
                        "the local derivative of multiplication is \"the value of the other factor\": a's "
                        "gradient uses b's data, and b's gradient uses a's data. ")
                     + _chain())


def value_tanh(Value):
    return _run_expr(tr("tanh 的梯度", "Gradient of tanh"), Value,
                     lambda x: (x * 2.0 + 1.0).tanh() * 3.0, [0.5],
                     tr("tanh 的局部导数是 1 − t²，t 是前向算出的 tanh 值（不是输入 x）。",
                        "the local derivative of tanh is 1 − t², where t is the tanh value from the forward "
                        "pass (not the input x). ") + _chain())


def value_pow(Value):
    return _run_expr(tr("__pow__ 的梯度", "Gradient of __pow__"), Value,
                     lambda x: (x ** 2 + x ** -1) * 3.0, [3.0],
                     tr("幂法则：d(xⁿ)/dx = n·xⁿ⁻¹（n 是指数 other，x 是 self 的 data）。",
                        "power rule: d(xⁿ)/dx = n·xⁿ⁻¹ (n is the exponent other, x is self's data). ") + _chain())


def value_relu(Value):
    return _run_expr(tr("relu 的梯度", "Gradient of relu"), Value,
                     lambda a, b: a.relu() * 3.0 + b.relu(), [2.0, -1.5],
                     tr("relu 的局部导数：输出 > 0 时为 1，否则为 0（正半边放行、负半边拦下）。",
                        "the local derivative of relu is 1 when the output is > 0 and 0 otherwise (the positive "
                        "side passes through, the negative side is blocked). ") + _chain())


def value_exp(Value):
    return _run_expr(tr("exp 的梯度", "Gradient of exp"), Value,
                     lambda x: (x * 2.0).exp() * 3.0, [0.7],
                     tr("eˣ 的导数就是 eˣ 自己——前向已经算好、存在输出节点的 data 里（不是输入的 data）。",
                        "the derivative of eˣ is eˣ itself: the forward pass already computed it and stored it in "
                        "the output node's data (not the input's data). ") + _chain())


def value_sub(Value):
    return _run_expr(tr("__neg__ / __sub__ 的梯度", "Gradient of __neg__ / __sub__"), Value,
                     lambda a, b: (a - b) + (1.0 - b), [5.0, 3.0],
                     tr("不用新写导数：取负 = 乘以 -1，减法 = 加上取负；"
                        "1.0 - b 走的是 __rsub__，注意方向是 other 减 self",
                        "no new derivative needed: negation = multiplying by -1, subtraction = adding the "
                        "negation; 1.0 - b goes through __rsub__, so mind the direction: other minus self"))


def value_div(Value):
    return _run_expr(tr("除法的梯度", "Gradient of division"), Value,
                     lambda a, b: a / b + 6.0 / a, [4.0, 2.0],
                     tr("除法经 __pow__ 实现：a / b = a · b⁻¹；6.0 / a 走 __rtruediv__（方向是 other 除以 self）。"
                        "先确认 ck.value_pow 已通过",
                        "division is implemented through __pow__: a / b = a · b⁻¹; 6.0 / a goes through "
                        "__rtruediv__ (the direction is other divided by self). Make sure ck.value_pow passes first"))


def gradient_reuse(Value):
    """Targets the classic "= instead of +=" bug: with b = a + a, a's gradient should be 2."""
    name = tr("节点复用的梯度累加", "Gradient accumulation for a reused node")
    try:
        a = Value(3.0)
        b = a + a
        b.backward()
        g = float(a.grad)
    except NotImplementedError:
        return report(name, False, tr("还有方法没有实现（仍是 NotImplementedError）",
                                      "some methods are not implemented yet (they still raise NotImplementedError)"))
    except Exception as e:  # noqa: BLE001
        return report(name, False, tr(f"运行时出错 {type(e).__name__}: {e}", f"error while running: {type(e).__name__}: {e}"))
    return report(name, close(g, 2.0),
                  tr(f"b = a + a 后 a.grad 应为 2，实际 {g}", f"after b = a + a, a.grad should be 2, got {g}"),
                  tr("_backward 里用 = 赋值会把另一条路径传来的梯度覆盖掉——"
                     "同一个节点被使用多次时，每条路径的梯度都要累加（+=）",
                     "assigning with = in _backward overwrites the gradient that arrived along the other path. "
                     "When the same node is used several times, the gradients from every path must add up (+=)"))


# ---------- exercises: backpropagation on paper ----------
def paper_backprop(grad_a, grad_b, grad_c):
    """The three gradients of L = (a*b + c)**2 at a=3, b=-1, c=5."""
    name = tr("纸上反向传播 L=(a·b+c)²", "Backpropagation on paper, L=(a·b+c)²")
    exp = (-4.0, 12.0, 4.0)
    got = (grad_a, grad_b, grad_c)
    for g, e, who in zip(got, exp, "abc"):
        if not close(g, e):
            return report(name, False, tr(f"∂L/∂{who} 期望 {e}，实际 {g}", f"expected ∂L/∂{who} = {e}, got {g}"),
                          tr("先算 d = a·b + c = 2，∂L/∂d = 2d = 4；"
                             "再用链式法则往回乘：∂L/∂a = 4·b，∂L/∂b = 4·a，∂L/∂c = 4",
                             "first compute d = a·b + c = 2 and ∂L/∂d = 2d = 4; "
                             "then multiply backward with the chain rule: ∂L/∂a = 4·b, ∂L/∂b = 4·a, ∂L/∂c = 4"))
    return report(name, True)


# ---------- gradient checking (as in CS231n) ----------
def numerical_grad(fn):
    """The learner's numerical-gradient function: compared with the analytic value 3x² + 2 on f(x) = x³ + 2x."""
    cases = [(2.0, 14.0), (-1.0, 5.0)]
    f = lambda x: x ** 3 + 2 * x  # noqa: E731
    for x, exp in cases:
        ok, got = safe_call("numerical_grad", fn, f, x)
        if not ok:
            return False
        if not close(got, exp, tol=1e-4):
            return report("numerical_grad", False,
                          tr(f"f(x)=x³+2x 在 x={x} 处期望约 {exp}，实际 {got}",
                             f"for f(x)=x³+2x at x={x} expected about {exp}, got {got}"),
                          tr("中心差分：(f(x + h) - f(x - h)) / (2 * h)，h 取 1e-5",
                             "central difference: (f(x + h) - f(x - h)) / (2 * h), with h = 1e-5"))
    return report("numerical_grad", True)


def torch_agreement(rel_err):
    """The relative error against PyTorch autograd should be < 1e-6."""
    name = tr("与 PyTorch autograd 对照", "Agreement with PyTorch autograd")
    try:
        v = float(rel_err)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数（相对误差），实际是 {type(rel_err).__name__}",
                                      f"expected a number (the relative error), got {type(rel_err).__name__}"))
    return report(name, 0 <= v < 1e-6,
                  tr(f"相对误差应 < 1e-6，实际 {v:.3g}", f"the relative error should be < 1e-6, got {v:.3g}"),
                  tr("相对误差 = |a - b| / max(|a|, |b|)；torch 张量要用 dtype=torch.float64 "
                     "并设 requires_grad=True，取梯度用 .grad.item()",
                     "relative error = |a - b| / max(|a|, |b|); create the torch tensors with dtype=torch.float64 "
                     "and requires_grad=True, and read the gradient with .grad.item()"))


# ---------- moons training ----------
def mlp_accuracy(acc):
    name = tr("moons 训练准确率", "moons training accuracy")
    try:
        v = float(acc)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(acc).__name__}",
                                      f"expected a number, got {type(acc).__name__}"))
    return report(name, 0.95 <= v <= 1.0,
                  tr(f"期望 ≥ 0.95（实测可到 1.00），实际 {v:.4f}", f"expected ≥ 0.95 (1.00 is reachable), got {v:.4f}"),
                  tr("常见原因：忘了在每步开头 zero_grad；标签没有变成 ±1；"
                     "学习率没有按 1.0 → 0.1 衰减；步数不够 100",
                     "common causes: forgetting zero_grad at the start of each step; labels not converted to ±1; "
                     "learning rate not decayed from 1.0 to 0.1; fewer than 100 steps"))
