"""129. Toroidal inference from certified readings and pre-reply ranking."""
import network126 as spatial


torch = spatial.torch
SIDE = 24
NAMES = ('decoder', 'ranker')
# Width, depth, stem inputs, local outputs. Two ranker inputs are derived.
_SIZES = dict(decoder=(640, 12, 4, 2), ranker=(320, 8, 10, 1))


def parameters(name):
    """Count linear weights, biases and affine normalization parameters."""
    width, depth, inputs, outputs = _SIZES[name]
    return (inputs+1+2+outputs)*width + outputs + depth*(8*width**2 + 7*width)


class _Torus(spatial._Module):
    def __init__(self, name, tiny):
        super().__init__()
        width, depth, inputs, outputs = _SIZES[name]
        if tiny:
            width, depth = 64, 2
        self.rank = name == 'ranker'
        self.stem = spatial._linear(inputs, width)
        self.blocks = torch.nn.Sequential(*(spatial._Block(width, depth, 0) for _ in range(depth)))
        self.norm = torch.nn.LayerNorm(width)
        self.readout = spatial._linear(width, outputs, gain=.2)

    def _local(self, x):
        return self.readout(self.norm(self.blocks(self.stem(x))))

    def forward(self, x):
        """Each candidate is scored independently of its slot and other proposals."""
        if not self.rank:
            if x.ndim != 4 or tuple(x.shape[1:]) != (SIDE, SIDE, 4):
                raise ValueError('Expected [batch,24,24,4] certified observations')
            return self._local(x).float()
        if x.ndim != 5 or tuple(x.shape[2:]) != (SIDE, SIDE, 8):
            raise ValueError('Expected [batch,candidates,24,24,8] proposals')
        batch, count = x.shape[:2]
        panel = x.flatten(0, 1)
        known, _, prior, proposal = panel.split(2, dim=-1)
        variance = (1.-known)*4.*prior*(1.-prior)
        local = self._local(torch.cat((panel, variance), dim=-1)).float().squeeze(-1)
        # Sum contributions at the 144 proposed origins. Dividing by
        # sqrt(144) keeps independent local score fluctuations on unit scale.
        score = (local*proposal.sum(dim=-1)).sum(dim=(1, 2))/12.
        return score.reshape(batch, count)


def build(name, tiny=False):
    """Use the caller's device and initialization seed."""
    if torch is None:
        raise ModuleNotFoundError('PyTorch is needed for the 129 networks')
    return _Torus(name, tiny)


def parity():
    """Compare FP32 tiny models without advancing the training random streams."""
    report = {}
    with torch.random.fork_rng(devices=[]), torch.device('cpu'), torch.no_grad():
        torch.default_generator.manual_seed(129)
        for name in NAMES:
            model = build(name, tiny=True).eval()
            if name == 'decoder':
                x = torch.rand(2, SIDE, SIDE, 4)
            else:
                x = torch.rand(2, 3, SIDE, SIDE, 8)
                x[..., 6:] = 0.
                x[..., ::4, 6] = 1.
            cpu = model(x)
            gpu = model.cuda()(x.cuda()).cpu()
            torch.testing.assert_close(cpu, gpu, rtol=2e-4, atol=2e-5)
            report[name] = float((gpu-cpu).abs().max().item())
    return report
