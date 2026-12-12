from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from neuralhydrology.training.regularization import BaseRegularization
from neuralhydrology.utils.config import Config

ONE_OVER_2PI_SQUARED = 1.0 / np.sqrt(2.0 * np.pi)


class BaseLoss(torch.nn.Module):
    """Base loss class.

    All losses extend this class by implementing `_get_loss`.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    prediction_keys : List[str]
        List of keys that will be predicted. During the forward pass, the passed `prediction` dict
        must contain these keys. Note that the keys listed here should be without frequency identifier.
    ground_truth_keys : List[str]
        List of ground truth keys that will be needed to compute the loss. During the forward pass, the
        passed `data` dict must contain these keys. Note that the keys listed here should be without
        frequency identifier.
    additional_data : List[str], optional
        Additional list of keys that will be taken from `data` in the forward pass to compute the loss.
        For instance, this parameter can be used to pass the variances that are needed to compute an NSE.
    output_size_per_target : int, optional
        Number of model outputs (per element in `prediction_keys`) connected to a single target variable, by default 1. 
        For example for regression, one output (last dimension in `y_hat`) maps to one target variable. For mixture 
        models (e.g. GMM and CMAL) the number of outputs per target corresponds to the number of distributions 
        (`n_distributions`).
    """

    def __init__(self,
                 cfg: Config,
                 prediction_keys: List[str],
                 ground_truth_keys: List[str],
                 additional_data: List[str] = None,
                 output_size_per_target: int = 1):
        super(BaseLoss, self).__init__()
        self._predict_last_n = _get_predict_last_n(cfg)
        self._frequencies = [f for f in self._predict_last_n.keys() if f not in cfg.no_loss_frequencies]
        self._output_size_per_target = output_size_per_target

        self._regularization_terms = []

        # names of ground truth and prediction keys to be unpacked and subset to predict_last_n items.
        self._prediction_keys = prediction_keys
        self._ground_truth_keys = ground_truth_keys

        # subclasses can use this list to register inputs to be unpacked during the forward call
        # and passed as kwargs to _get_loss() without subsetting.
        self._additional_data = []
        if additional_data is not None:
            self._additional_data = additional_data

        # all classes allow per-target weights for multi-target settings. By default, all targets are weighted equally
        if cfg.target_loss_weights is None:
            weights = torch.tensor([1 / len(cfg.target_variables) for _ in range(len(cfg.target_variables))])
        else:
            if len(cfg.target_loss_weights) == len(cfg.target_variables):
                weights = torch.tensor(cfg.target_loss_weights)
            else:
                raise ValueError("Number of weights must be equal to the number of target variables")
        self._target_weights = weights

    def forward(self, prediction: Dict[str, torch.Tensor],
                data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Calculate the loss.

        Parameters
        ----------
        prediction : Dict[str, torch.Tensor]
            Dictionary of predictions for each frequency. If more than one frequency is predicted,
            the keys must have suffixes ``_{frequency}``. For the required keys, refer to the documentation
            of the concrete loss.
        data : Dict[str, torch.Tensor]
            Dictionary of ground truth data for each frequency. If more than one frequency is predicted,
            the keys must have suffixes ``_{frequency}``. For the required keys, refer to the documentation
            of the concrete loss.

        Returns
        -------
        torch.Tensor
            The overall calculated loss.
        Dict[str, torch.Tensor]
            The individual components of the loss (e.g., regularization terms). 'total_loss' contains the overall loss.
        """
        # unpack loss-specific additional arguments
        kwargs = {key: data[key] for key in self._additional_data}

        losses = []
        prediction_sub, ground_truth_sub = {}, {}
        for freq in self._frequencies:
            if self._predict_last_n[freq] == 0:
                continue  # no predictions for this frequency
            freq_suffix = '' if freq == '' else f'_{freq}'

            # apply predict_last_n and mask for all outputs of this frequency at once
            freq_pred, freq_gt = self._subset_in_time(
                {key: prediction[f'{key}{freq_suffix}'] for key in self._prediction_keys},
                {key: data[f'{key}{freq_suffix}'] for key in self._ground_truth_keys}, self._predict_last_n[freq])

            # remember subsets for multi-frequency component
            prediction_sub.update({f'{key}{freq_suffix}': freq_pred[key] for key in freq_pred.keys()})
            ground_truth_sub.update({f'{key}{freq_suffix}': freq_gt[key] for key in freq_gt.keys()})

            for n_target, weight in enumerate(self._target_weights):
                # subset the model outputs and ground truth corresponding to this particular target
                target_pred, target_gt = self._subset_target(freq_pred, freq_gt, n_target)

                # model hook to subset additional data, which might be different for different losses
                kwargs_sub = self._subset_additional_data(kwargs, n_target)

                loss = self._get_loss(target_pred, target_gt, **kwargs_sub)
                losses.append(loss * weight)

        loss = torch.sum(torch.stack(losses))
        total_loss = loss.clone()
        all_losses = defaultdict(lambda: 0)
        all_losses['loss'] = loss
        for reg_module in self._regularization_terms:
            # Build the data dictionary that will be passed to the regularization term
            other_model_data = {k: v for k, v in prediction.items() if k not in self._prediction_keys}
        
            # Add dynamic inputs (x_d) if available
            if "x_d" in data:
                other_model_data["inputs"] = data["x_d"]
        
            # Optionally add static attributes or other data if your regularization might use them
            if "x_s" in data:
                other_model_data["static"] = data["x_s"]
        
            reg_out = reg_module(prediction_sub, ground_truth_sub, other_model_data)
            total_loss += reg_module.weight * reg_out
            all_losses[reg_module.name] += reg_out

        all_losses['total_loss'] = total_loss
        return total_loss, all_losses

    @staticmethod
    def _subset_in_time(prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor],
                        predict_last_n: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        ground_truth_sub = {key: gt[:, -predict_last_n:, :] for key, gt in ground_truth.items()}
        prediction_sub = {key: pred[:, -predict_last_n:, :] for key, pred in prediction.items()}

        return prediction_sub, ground_truth_sub

    def _subset_target(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor],
                       n_target: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        # determine which output neurons correspond to the n_target target variable
        start = n_target * self._output_size_per_target
        end = (n_target + 1) * self._output_size_per_target
        prediction_sub = {key: pred[:, :, start:end] for key, pred in prediction.items()}

        # subset target by slicing to keep shape [bs, seq, 1]
        ground_truth_sub = {key: gt[:, :, n_target:n_target + 1] for key, gt in ground_truth.items()}

        return prediction_sub, ground_truth_sub

    @staticmethod
    def _subset_additional_data(additional_data: Dict[str, torch.Tensor], n_target: int) -> Dict[str, torch.Tensor]:
        # by default, nothing happens
        return additional_data

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        raise NotImplementedError

    def set_regularization_terms(self, regularization_modules: List[BaseRegularization]):
        """Register the passed regularization terms to be added to the loss function.

        Parameters
        ----------
        regularization_modules : List[BaseRegularization]
            List of regularization functions to be added to the loss during `forward`.
        """
        self._regularization_terms = regularization_modules


class MaskedMSELoss(BaseLoss):
    """Mean squared error loss.

    To use this loss in a forward pass, the passed `prediction` dict must contain
    the key ``y_hat``, and the `data` dict must contain ``y``.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    """

    def __init__(self, cfg: Config):
        super(MaskedMSELoss, self).__init__(cfg, prediction_keys=['y_hat'], ground_truth_keys=['y'])

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y'])
        loss = 0.5 * torch.mean((prediction['y_hat'][mask] - ground_truth['y'][mask])**2)
        return loss


class MaskedRMSELoss(BaseLoss):
    """Root mean squared error loss.

    To use this loss in a forward pass, the passed `prediction` dict must contain
    the key ``y_hat``, and the `data` dict must contain ``y``.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    """

    def __init__(self, cfg: Config):
        super(MaskedRMSELoss, self).__init__(cfg, prediction_keys=['y_hat'], ground_truth_keys=['y'])

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y'])
        loss = torch.sqrt(0.5 * torch.mean((prediction['y_hat'][mask] - ground_truth['y'][mask])**2))
        return loss


class MaskedNSELoss(BaseLoss):
    """Basin-averaged Nash--Sutcliffe Model Efficiency Coefficient loss.

    To use this loss in a forward pass, the passed `prediction` dict must contain
    the key ``y_hat``, and the `data` dict must contain ``y`` and ``per_basin_target_stds``.

    A description of the loss function is available in [#]_.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    eps: float, optional
        Small constant for numeric stability.

    References
    ----------
    .. [#] Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., and Nearing, G.: "Towards learning
       universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets"
       *Hydrology and Earth System Sciences*, 2019, 23, 5089-5110, doi:10.5194/hess-23-5089-2019
    """

    def __init__(self, cfg: Config, eps: float = 0.1):
        super(MaskedNSELoss, self).__init__(cfg,
                                            prediction_keys=['y_hat'],
                                            ground_truth_keys=['y'],
                                            additional_data=['per_basin_target_stds'])
        self.eps = eps

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y'])
        y_hat = prediction['y_hat'][mask]
        y = ground_truth['y'][mask]
        per_basin_target_stds = kwargs['per_basin_target_stds']
        # expand dimension 1 to predict_last_n
        per_basin_target_stds = per_basin_target_stds.expand_as(prediction['y_hat'])[mask]

        squared_error = (y_hat - y)**2
        weights = 1 / (per_basin_target_stds + self.eps)**2
        scaled_loss = weights * squared_error
        return torch.mean(scaled_loss)

    @staticmethod
    def _subset_additional_data(additional_data: Dict[str, torch.Tensor], n_target: int) -> Dict[str, torch.Tensor]:
        # here we need to subset the per_basin_target_stds. We slice to keep the shape of [bs, seq, 1]
        return {key: value[:, :, n_target:n_target + 1] for key, value in additional_data.items()}


class MaskedGMMLoss(BaseLoss):
    """Average negative log-likelihood for a gaussian mixture model (GMM). 

    This loss provides the negative log-likelihood for GMMs, which is their standard loss function. Our particular 
    implementation is adapted from from [#]_.  

    Parameters
    ----------
    cfg : Config
        The run configuration.
    eps : float, optional
        Small constant for numeric stability.

    References
    ----------
    .. [#] D. Ha: Mixture density networks with tensorflow. blog.otoro.net, 
           URL: http://blog.otoro.net/2015/11/24/mixture-density-networks-with-tensorflow, 2015.
    """

    def __init__(self, cfg: Config, eps: float = 1e-10):
        super(MaskedGMMLoss, self).__init__(cfg,
                                            prediction_keys=['mu', 'sigma', 'pi'],
                                            ground_truth_keys=['y'],
                                            output_size_per_target=cfg.n_distributions)
        self.eps = eps

    @staticmethod
    def _gaussian_distribution(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # make |mu|=K copies of y, subtract mu, divide by sigma
        result = (y.expand_as(mu) - mu) * torch.reciprocal(sigma)
        result = -0.5 * (result * result)
        return (torch.exp(result) * torch.reciprocal(sigma)) * ONE_OVER_2PI_SQUARED

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y']).any(1).any(1)
        y = ground_truth['y'][mask]
        m = prediction['mu'][mask]
        s = prediction['sigma'][mask]
        p = prediction['pi'][mask]

        result = self._gaussian_distribution(m, s, y) * p
        result = torch.sum(result, dim=-1)
        result = -torch.log(result + self.eps)  # epsilon stability
        return torch.mean(result)


class MaskedCMALLoss(BaseLoss):
    """Average negative log-likelihood for a model that uses the CMAL head. 
    
    Parameters
    ----------
    cfg : Config
        The run configuration.
    eps : float, optional
        Small constant for numeric stability.
    """

    def __init__(self, cfg: Config, eps: float = 1e-8):
        super(MaskedCMALLoss, self).__init__(cfg,
                                             prediction_keys=['mu', 'b', 'tau', 'pi'],
                                             ground_truth_keys=['y'],
                                             output_size_per_target=cfg.n_distributions)
        self.eps = eps  # stability epsilon

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y']).any(1).any(1)
        y = ground_truth['y'][mask]
        m = prediction['mu'][mask]
        b = prediction['b'][mask]
        t = prediction['tau'][mask]
        p = prediction['pi'][mask]

        error = y - m
        log_like = torch.log(t) + \
                   torch.log(1.0 - t) - \
                   torch.log(b) - \
                   torch.max(t * error, (t - 1.0) * error) / b
        log_weights = torch.log(p + self.eps)

        result = torch.logsumexp(log_weights + log_like, dim=2)
        result = -torch.mean(torch.sum(result, dim=1))
        return result


class MaskedUMALLoss(BaseLoss):
    """Average negative log-likelihood for a model that uses the UMAL head. 

    Parameters
    ----------
    cfg : Config
        The run configuration.
    eps : float, optional
        Small constant for numeric stability.
    """

    def __init__(self, cfg, eps: float = 1e-5):
        super(MaskedUMALLoss, self).__init__(cfg,
                                             prediction_keys=['mu', 'b'],
                                             ground_truth_keys=['y_extended', 'tau'],
                                             output_size_per_target=2)
        self.eps = eps
        self._n_taus_count = cfg.n_taus
        self._n_taus_log = torch.as_tensor(np.log(cfg.n_taus).astype('float32'))

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y_extended']).any(1).any(1)
        y = ground_truth['y_extended'][mask]
        t = ground_truth['tau'][mask]
        m = prediction['mu'][mask]
        b = prediction['b'][mask]

        # compute log likelihood
        error = y - m
        log_like = torch.log(t) + \
                   torch.log(1.0 - t) - \
                   torch.log(b) - \
                   torch.max(t * error, (t - 1.0) * error) / b

        original_batch_size = int(log_like.shape[0] / self._n_taus_count)
        log_like_split = torch.cat(log_like[:, :, :].split(original_batch_size, 0), 2)

        result = torch.logsumexp(log_like_split, dim=2) - self._n_taus_log
        result = -torch.mean(torch.sum(result, dim=1))
        return result

class MaskedNSELogLoss(MaskedNSELoss):

    def __init__(
        self,
        cfg: Config,
        eps: float = 0.1
    ):
        super().__init__(cfg, eps=eps)

        self.log_weight = getattr(cfg, "log_weight", 0.25)
        self.eps = eps

    def _get_loss(
        self,
        prediction: Dict[str, torch.Tensor],
        ground_truth: Dict[str, torch.Tensor],
        **kwargs
    ):
        # Original NSE loss
        nse_loss = super()._get_loss(
            prediction,
            ground_truth,
            **kwargs
        )

        mask = ~torch.isnan(ground_truth['y'])

        y_hat = prediction['y_hat'][mask]
        y = ground_truth['y'][mask]

        y_hat_pos = torch.clamp(y_hat, min=0.0)

        log_mse = torch.mean(
            (
                torch.log1p(y_hat_pos)
                - torch.log1p(y)
            ) ** 2
        )

        return nse_loss + self.log_weight * log_mse

class PeakWeightedNSELoss(MaskedNSELoss):
    """
    NSE loss with extra weight on flows above the basin-specific
    90th percentile flow.
    """
    def __init__(
        self,
        cfg: Config,
        eps: float = 0.1,
        peak_weight: float = 3.0,
        percentile: float = 0.9,
    ):
        super().__init__(cfg, eps=eps)
        self.peak_weight = peak_weight
        self.percentile = percentile
        
    def _get_loss(
        self,
        prediction: Dict[str, torch.Tensor],
        ground_truth: Dict[str, torch.Tensor],
        **kwargs,
    ):
        y_hat_full = prediction["y_hat"]
        y_full = ground_truth["y"]
        
        # Standard NSE weights
        per_basin_target_stds = kwargs["per_basin_target_stds"]
        per_basin_target_stds = per_basin_target_stds.expand_as(y_full)
        
        # Default weight = 1
        flow_weights = torch.ones_like(y_full)
        
        # Compute Q90 separately for each basin in batch
        for i in range(y_full.shape[0]):
            valid = ~torch.isnan(y_full[i])
            if valid.sum() == 0:
                continue
            q90 = torch.quantile(
                y_full[i][valid],
                self.percentile
            )
            flow_weights[i][valid & (y_full[i] > q90)] = self.peak_weight
        
        # Apply mask
        mask = ~torch.isnan(y_full)
        y_hat = y_hat_full[mask]
        y = y_full[mask]
        
        nse_weights = (
            1.0 /
            (per_basin_target_stds[mask] + self.eps) ** 2
        )
        
        peak_weights = flow_weights[mask]
        squared_error = (y_hat - y) ** 2
        
        loss = torch.mean(
            nse_weights *
            peak_weights *
            squared_error
        )
        return loss


class NSEWithPrecipMonotonicityLoss(MaskedNSELoss):

    def __init__(
        self,
        cfg,
        eps=0.1,
        monotonicity_weight=0.01
    ):
        super().__init__(cfg, eps=eps)

        self.monotonicity_weight = monotonicity_weight

        if "x_d" not in self._additional_data:
            self._additional_data.append("x_d")

    @staticmethod
    def _subset_additional_data(
        additional_data: Dict[str, torch.Tensor],
        n_target: int
    ):
        return {
            "per_basin_target_stds":
                additional_data["per_basin_target_stds"][
                    :, :, n_target:n_target+1
                ],
    
            "x_d":
                additional_data["x_d"]
        }

    def _get_loss(
        self,
        prediction,
        ground_truth,
        **kwargs
    ):

        nse_loss = super()._get_loss(
            prediction,
            ground_truth,
            **kwargs
        )

        mask = ~torch.isnan(ground_truth["y"])

        y_hat = prediction["y_hat"]

        prcp = kwargs["x_d"]["prcp(mm/day)"]

        valid_y_hat = torch.where(
            mask,
            y_hat,
            torch.zeros_like(y_hat)
        )

        cumulative_runoff = valid_y_hat.sum()

        dQ_dP = torch.autograd.grad(
            cumulative_runoff,
            prcp,
            create_graph=True,
            retain_graph=True
        )[0]

        monotonicity_loss = (
            torch.relu(-dQ_dP)
            .pow(2)
            .mean()
        )

        return (
            nse_loss
            + self.monotonicity_weight * monotonicity_loss
        )

class NSELogLoss(MaskedNSELoss):

    def __init__(
        self,
        cfg: Config,
        eps: float = 0.1,
        log_weight: float = 0.1
    ):
        super().__init__(cfg, eps=eps)

        self.log_weight = log_weight

    def _get_loss(
        self,
        prediction: Dict[str, torch.Tensor],
        ground_truth: Dict[str, torch.Tensor],
        **kwargs
    ):

        nse_loss = super()._get_loss(
            prediction,
            ground_truth,
            **kwargs
        )

        mask = ~torch.isnan(ground_truth["y"])

        y_hat = prediction["y_hat"][mask]
        y = ground_truth["y"][mask]

        # avoid negative values inside log
        y_hat = torch.clamp(y_hat, min=0.0)
        y = torch.clamp(y, min=0.0)

        log_mse = torch.mean(
            (
                torch.log1p(y_hat)
                - torch.log1p(y)
            ) ** 2
        )

        return (
            nse_loss
            + self.log_weight * log_mse
        )

class NSEWaterBalanceLoss(MaskedNSELoss):

    def __init__(
        self,
        cfg: Config,
        eps: float = 0.1,
        wb_weight: float = 0.01
    ):
        super().__init__(cfg, eps=eps)

        self.wb_weight = wb_weight

    def _get_loss(
        self,
        prediction,
        ground_truth,
        **kwargs
    ):

        nse_loss = super()._get_loss(
            prediction,
            ground_truth,
            **kwargs
        )

        y_hat = prediction["y_hat"]
        y = ground_truth["y"]

        mask = ~torch.isnan(y)

        y_hat_valid = torch.where(
            mask,
            y_hat,
            torch.zeros_like(y_hat)
        )

        y_valid = torch.where(
            mask,
            y,
            torch.zeros_like(y)
        )

        pred_volume = y_hat_valid.sum(dim=1)
        obs_volume = y_valid.sum(dim=1)

        wb_loss = torch.mean(
            (
                (pred_volume - obs_volume)
                / (obs_volume.abs() + 1e-6)
            ) ** 2
        )

        return (
            nse_loss
            + self.wb_weight * wb_loss
        )

class MaskedNSEAPFBLoss(MaskedNSELoss):
    """NSE loss with Annual Peak Flow Bias (APFB) penalty."""

    def __init__(
        self,
        cfg,
        eps: float = 0.1,
        peak_weight: float = 0.1,
    ):
        super().__init__(cfg, eps=eps)

        self.peak_weight = peak_weight

    def _get_loss(
        self,
        prediction: dict[str, torch.Tensor],
        data: dict[str, torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:

        # Standard NSE loss
        nse_loss = super()._get_loss(
            prediction=prediction,
            data=data,
            **kwargs,
        )

        y_hat = prediction["y_hat"]
        y = data["y"]

        mask = ~torch.isnan(y)

        y_hat = y_hat[mask]
        y = y[mask]

        y_hat = torch.clamp(y_hat, min=0.0)
        y = torch.clamp(y, min=0.0)

        # Peak flows
        peak_obs = torch.max(y)
        peak_sim = torch.max(y_hat)

        # APFB = |peak_sim / peak_obs - 1|
        apfb = torch.abs(
            peak_sim / (peak_obs + self.eps) - 1.0
        )

        return nse_loss + self.peak_weight * apfb


def _get_predict_last_n(cfg: Config) -> dict:
    predict_last_n = cfg.predict_last_n
    if isinstance(predict_last_n, int):
        predict_last_n = {'': predict_last_n}
    if len(predict_last_n) == 1:
        predict_last_n = {'': list(predict_last_n.values())[0]}  # if there's only one frequency, we omit its identifier
    return predict_last_n
