from ntops_lab.kernels.linear.mm import run as _mm


def run(*inputs):
    a, b, c = inputs

    # ``torch.linalg.multi_dot`` (the reference) picks the cheapest association,
    # which for three operands is not always left-to-right.  Evaluating
    # ``a @ b`` first costs ``m*n*k + m*k*p`` multiply-adds, while
    # ``b @ c`` first costs ``n*k*p + m*n*p``; pick the smaller one.
    left_cost = a.shape[0] * b.shape[1] * (b.shape[0] + c.shape[1])
    right_cost = b.shape[1] * c.shape[1] * (b.shape[0] + a.shape[0])

    if right_cost < left_cost:
        return _mm(a, _mm(b, c))

    return _mm(_mm(a, b), c)