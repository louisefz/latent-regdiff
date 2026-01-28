import torch


class DiffusionSchedule:
    """Holds precomputed diffusion schedule tensors and provides utility methods."""

    def __init__(self, T=1000, device='cpu'):
        self.T = T
        self.betas = torch.linspace(1e-4, 0.02, T).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self

    def extract(self, a, t, shape):
        return a.gather(0, t).reshape(-1, 1, 1).expand(shape)

    def q_sample(self, x_0, t, noise):
        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_alpha * x_0 + sqrt_one_minus * noise

    def get_v(self, x_0, noise, t):
        """Compute velocity target: v = sqrt_alpha * noise - sqrt_one_minus * x_0."""
        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_alpha * noise - sqrt_one_minus * x_0

    def predict_x0_from_v(self, x_t, v, t):
        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return sqrt_alpha * x_t - sqrt_one_minus * v

    def predict_noise_from_v(self, x_t, v, t):
        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return sqrt_alpha * v + sqrt_one_minus * x_t

    def predict_x0_from_noise(self, x_t, noise, t):
        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus * noise) / sqrt_alpha


@torch.no_grad()
def p_sample_loop_ddpm(model, schedule, x_0, shape, cfg_w=0.3, labels=None,
                       prediction_type="velocity"):
    """DDPM reverse sampling loop."""
    device = schedule.betas.device
    y_t = x_0

    for t in reversed(range(schedule.T)):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        beta = schedule.betas[t]
        alpha = schedule.alphas[t]
        alpha_bar = schedule.alphas_cumprod[t]

        if t > 0:
            alpha_bar_prev = schedule.alphas_cumprod[t - 1]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)
        beta_tild = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar) * beta

        pred = model.cfg_eps_sampling(y_t, t_batch, x_0, cfg_w=cfg_w, labels=labels)

        if prediction_type == "velocity":
            noise_t = schedule.predict_noise_from_v(y_t, pred, t_batch)
        else:
            noise_t = pred

        if t > 0:
            z = torch.randn_like(y_t)
        else:
            z = torch.zeros_like(y_t)

        y_t = (1 / torch.sqrt(alpha)) * (
            y_t - (1 - alpha) / torch.sqrt(1 - alpha_bar) * noise_t
        ) + torch.sqrt(beta_tild) * z

    return y_t


@torch.no_grad()
def p_sample_loop_ddim(model, schedule, x_0, shape, cfg_w=0.3, labels=None,
                       ddim_steps=50, eta=0.0, prediction_type="velocity"):
    """DDIM reverse sampling loop."""
    device = schedule.betas.device
    y_t = x_0

    timesteps = torch.linspace(0, schedule.T - 1, ddim_steps).long().to(device)
    timesteps = torch.flip(timesteps, dims=[0])

    for i, t in enumerate(timesteps):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        alpha_bar_t = schedule.alphas_cumprod[t]

        if i < len(timesteps) - 1:
            alpha_bar_prev = schedule.alphas_cumprod[timesteps[i + 1]]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)

        pred = model.cfg_eps_sampling(y_t, t_batch, x_0, cfg_w=cfg_w, labels=labels)

        if prediction_type == "velocity":
            noise_t = schedule.predict_noise_from_v(y_t, pred, t_batch)
        else:
            noise_t = pred

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1 - alpha_bar_t)
        x_0_pred = (y_t - sqrt_one_minus_alpha_bar_t * noise_t) / sqrt_alpha_bar_t

        if i == len(timesteps) - 1:
            y_t = x_0_pred
        else:
            sigma = (
                eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t))
                * torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)
            )
            y_t = (
                torch.sqrt(alpha_bar_prev) * x_0_pred
                + torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * noise_t
            )
            if eta > 0:
                z = torch.randn_like(y_t)
                y_t += sigma * z

    return y_t
