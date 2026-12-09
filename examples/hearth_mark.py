import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

pred = Tensor([[0.0, 2.0, 3.0], [1.25, 1.5, 1.0]])
target = Tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 4.0]])

show("原差", (pred - target).square())

attempt("宽", lambda: pred.huber_loss(target, delta=2.0, reduction="none"))
attempt("窄", lambda: pred.huber_loss(target, delta=1.0, reduction="none"))
attempt("滑宽", lambda: nn.SmoothL1Loss(beta=2.0, reduction="none")(pred, target))
attempt("滑窄", lambda: nn.SmoothL1Loss(beta=1.0, reduction="none")(pred, target))

def graded(kind):
    p = Tensor([[0.0, 2.0, 3.0], [1.25, 1.5, 1.0]])
    t = Tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 4.0]])
    if kind == "宽":
        p.huber_loss(t, delta=2.0, reduction="sum").backward()
    else:
        nn.SmoothL1Loss(beta=2.0, reduction="sum")(p, t).backward()
    return p.grad

for name in ("宽梯度", "滑梯度"):
    try:
        show(name, graded("宽" if name == "宽梯度" else "滑"))
    except Exception as exc:
        traceback.print_exc()
        print(name, type(exc).__name__, exc)
