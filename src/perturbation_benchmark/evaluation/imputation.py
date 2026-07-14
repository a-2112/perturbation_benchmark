"""
Imputation methods for incremental deletion evaluation.
Creates fully-obfuscated baseline tensors used during pixel deletion.
 
Types:
  - gaussian: additive Gaussian noise (scale = std of noise)
  - class_conditional: swap pixels to opposite-class statistics -> binary setting (needs label)
  - constant: fill with per-channel constant (default: channel mean)
  - blur: heavy average-pooling blur
"""
 
import torch
import torch.nn.functional as F
 
 
class Impute:
    available_types = ["gaussian", "class_conditional", "constant", "blur"]
 
    def __init__(self,
                 type_name="gaussian",
                 scale=1.0,
                 # class-conditional options
                 positive_class=1,
                 negative_class=0,
                 ignore_index=255,
                 offsets=(0.0, 0.0),
                 # constant options
                 constant_value=None,
                 # blur options
                 blur_kernel=15):
        """
        Args:
            type_name: imputation strategy
            scale: noise std (gaussian) or mixing weight in [0,1] (others)
            positive_class: label index of the target/attribution class
            negative_class: label index of the non-target class
            ignore_index: label index to leave untouched
            offsets: (offset_negative, offset_positive) — multiplied with per-class
                     std when computing replacement values
            constant_value: per-channel fill value tensor (constant only)
            blur_kernel: kernel size for average-pooling blur
        """
        if type_name not in self.available_types:
            raise ValueError(f"Unknown imputation type '{type_name}'. "
                             f"Choose from {self.available_types}")
 
        self.type_name = type_name
        self.scale = scale
        self.positive_class = positive_class
        self.negative_class = negative_class
        self.ignore_index = ignore_index
        self.offsets = offsets
        self.constant_value = constant_value
        self.blur_kernel = blur_kernel
 
    def __call__(self, input_tensor, **kwargs):
        """Return a fully obfuscated version of input_tensor."""
        method = getattr(self, self.type_name)
        baseline = method(input_tensor, **kwargs)
 
        # For non-Gaussian types, scale is a mixing weight in [0,1]
        if self.type_name != "gaussian":
            w = max(0.0, min(1.0, float(self.scale)))
            return (1.0 - w) * input_tensor + w * baseline
        return baseline
 
    def gaussian(self, input_tensor, **kwargs):
        noise = torch.randn_like(input_tensor) * self.scale
        return input_tensor + noise
 
    def constant(self, input_tensor, **kwargs):
        if self.constant_value is None:
            const = input_tensor.mean(dim=(-2, -1), keepdim=True)
        else:
            const = self.constant_value.to(input_tensor.device)
            if const.dim() == 3:
                const = const.unsqueeze(0).expand_as(input_tensor)
            elif const.dim() == 4 and const.shape[0] == 1:
                const = const.expand_as(input_tensor)
        return const
 
    def blur(self, input_tensor, **kwargs):
        k = int(self.blur_kernel)
        if k % 2 == 0:
            k += 1
        pad = k // 2
        return F.avg_pool2d(
            F.pad(input_tensor, (pad, pad, pad, pad), mode="reflect"),
            kernel_size=k, stride=1)
 
    @torch.no_grad()
    def class_conditional(self, input_tensor, label=None, **kwargs):
        """
        Swap each pixel to opposite-class statistics:
          - positive-class pixels -> filled with negative-class mean (+ offset * std)
          - negative-class pixels -> filled with positive-class mean (+ offset * std)
          - ignored pixels (label == ignore_index) -> left untouched
 
        Stats (mean, std) are computed per image, per channel from the input tensor.
        """
        if label is None:
            raise ValueError("class_conditional requires a 'label' tensor")
 
        x = input_tensor
        B, C, H, W = x.shape
        device = x.device
 
        if label.dim() == 3:
            label = label.unsqueeze(1)
        label = label.to(device)
 
        out = x.clone()
 
        mu_neg = torch.zeros((B, C, 1, 1), device=device)
        std_neg = torch.zeros((B, C, 1, 1), device=device)
        mu_pos = torch.zeros((B, C, 1, 1), device=device)
        std_pos = torch.zeros((B, C, 1, 1), device=device)
 
        for b in range(B):
            lb = label[b, 0]
            mask_neg = (lb == self.negative_class)
            mask_pos = (lb == self.positive_class)
            valid = (lb != self.ignore_index)
            xb = x[b]
 
            def masked_stats(mask):
                if mask.any():
                    vals = xb[:, mask]
                    mu = vals.mean(dim=1, keepdim=True).view(C, 1, 1)
                    sd = vals.std(dim=1, unbiased=False, keepdim=True).view(C, 1, 1)
                else:
                    v = xb[:, valid]
                    mu = v.mean(dim=1, keepdim=True).view(C, 1, 1)
                    sd = v.std(dim=1, unbiased=False, keepdim=True).view(C, 1, 1)
                return mu, sd
 
            mu_neg[b], std_neg[b] = masked_stats(mask_neg)
            mu_pos[b], std_pos[b] = masked_stats(mask_pos)
 
        # Replacement values: each class gets filled with the opposite-class stats
        pos_like = mu_pos + self.offsets[1] * std_pos   # used to fill negative-class pixels
        neg_like = mu_neg + self.offsets[0] * std_neg    # used to fill positive-class pixels
 
        mask_neg_full = (label == self.negative_class).expand(-1, C, -1, -1)
        mask_pos_full = (label == self.positive_class).expand(-1, C, -1, -1)
        mask_valid = (label != self.ignore_index).expand(-1, C, -1, -1)
 
        pos_like_full = pos_like.expand(B, C, H, W)
        neg_like_full = neg_like.expand(B, C, H, W)
 
        # Negative-class pixels get positive-class values, and vice versa
        out = torch.where(mask_neg_full & mask_valid, pos_like_full, out)
        out = torch.where(mask_pos_full & mask_valid, neg_like_full, out)
 
        return out