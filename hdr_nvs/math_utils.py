import torch
import torch.nn.functional as F

C0 = 0.28209479177387814


def quaternion_to_matrix(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ), dim=-1).reshape(*q.shape[:-1], 3, 3)


def eval_sh(degree, coeffs, directions):
    """Real SH in the 3DGS ordering; coeffs: [N,K,3], dirs: [N,3]."""
    if not 0 <= degree <= 3:
        raise ValueError("SH degree must be between 0 and 3")
    x, y, z = directions.unbind(-1)
    bases = [torch.full_like(x, C0)]
    if degree >= 1:
        c = 0.4886025119029199
        bases += [-c*y, c*z, -c*x]
    if degree >= 2:
        bases += [1.0925484305920792*x*y, -1.0925484305920792*y*z,
                  0.31539156525252005*(2*z*z-x*x-y*y),
                  -1.0925484305920792*x*z, 0.5462742152960396*(x*x-y*y)]
    if degree >= 3:
        bases += [-0.5900435899266435*y*(3*x*x-y*y), 2.890611442640554*x*y*z,
                  -0.4570457994644658*y*(4*z*z-x*x-y*y),
                  0.3731763325901154*z*(2*z*z-3*x*x-3*y*y),
                  -0.4570457994644658*x*(4*z*z-x*x-y*y),
                  1.445305721320277*z*(x*x-y*y), -0.5900435899266435*x*(x*x-3*y*y)]
    return (torch.stack(bases, dim=-1)[..., None] * coeffs[:, :len(bases)]).sum(1)
