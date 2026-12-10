"""Fine-tune the warmed-up head. Plain Lightning, full batch, a few hundred steps."""

import torch
import torch.nn.functional as F

from .model import SeraNet, warm_start


def train(cfg, xp, xn, y, dev: str) -> SeraNet:
    import lightning as L
    from torch.utils.data import DataLoader, TensorDataset

    class LitSera(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = SeraNet(cfg.dropout)

        def forward(self, x):
            return self.net(x)

        def training_step(self, batch, _):
            x, target = batch
            loss = F.binary_cross_entropy_with_logits(self(x), target)
            self.log('train_loss', loss, prog_bar=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=cfg.lr)

    torch.manual_seed(cfg.seed)
    lit = LitSera()
    warm_start(lit.net, cfg.base_head)

    x_all = torch.cat([xp, xn])
    loader = DataLoader(TensorDataset(x_all, y), batch_size=len(x_all), shuffle=True)
    L.Trainer(max_epochs=cfg.steps, accelerator='auto', devices=1, logger=False,
              enable_checkpointing=False, enable_progress_bar=False).fit(lit, loader)

    # Lightning hands the model back on CPU after fit(), so pin it again
    lit.net.eval().to(dev)
    return lit.net
