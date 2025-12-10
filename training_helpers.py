"""
Helpers pour l'entraînement avec PyTorch Lightning
Contient les wrappers, callbacks et utilitaires
"""

import os
import warnings
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
import golois
from config import TrainingConfig, PLANES, MOVES, BOARD_SIZE
from models import get_model_class


# ==================== Context Managers ====================
class suppress_output:
    """Supprime stdout et stderr"""
    def __enter__(self):
        self.null_fd = os.open(os.devnull, os.O_WRONLY)
        self.saved_stdout = os.dup(1)
        self.saved_stderr = os.dup(2)
        os.dup2(self.null_fd, 1)
        os.dup2(self.null_fd, 2)
        os.close(self.null_fd)
    
    def __exit__(self, exc_type, exc_value, traceback):
        os.dup2(self.saved_stdout, 1)
        os.dup2(self.saved_stderr, 2)
        os.close(self.saved_stdout)
        os.close(self.saved_stderr)


class suppress_optuna_spam:
    """Supprime les logs verbeux de PyTorch Lightning et Optuna"""
    def __enter__(self):
        # Supprimer les logs de PyTorch Lightning
        self.pl_logger = logging.getLogger("pytorch_lightning")
        self.original_pl_level = self.pl_logger.level
        self.pl_logger.setLevel(logging.ERROR)

        # Capturer et filtrer les avertissements
        self.warning_filter = warnings.catch_warnings()
        self.warning_filter.__enter__()
        warnings.filterwarnings(
            "ignore", 
            message=".*You called .self.log.* but have no logger configured.*"
        )
        warnings.filterwarnings(
            "ignore",
            message=".*sync_dist=True.*"
        )
        warnings.filterwarnings(
            "ignore",
            message=".*does not have many workers.*"
        )
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.pl_logger.setLevel(self.original_pl_level)
        self.warning_filter.__exit__(exc_type, exc_value, traceback)


# ==================== Lightning Module ====================
class GoLightningModel(pl.LightningModule):
    """Wrapper Lightning pour le modèle de Go"""

    def __init__(self, config: TrainingConfig | dict | None = None, network: torch.nn.Module | None = None, **kwargs):
        """
        Accept optional config and network so load_from_checkpoint can call __init__ without positional args.
        If config is a dict (saved hparams), try to normalize it to TrainingConfig.
        If network is None and config contains model_name, attempt to instantiate the network from MODEL_REGISTRY.
        """
        super().__init__()

        # Normalize config: accept dict (from saved hparams) or TrainingConfig or None
        if isinstance(config, dict):
            try:
                config = TrainingConfig.from_dict(config)
            except Exception:
                try:
                    config = TrainingConfig(**config)
                except Exception:
                    config = TrainingConfig()
        if config is None:
            config = TrainingConfig()

        self.config = config
        self.lr = getattr(config, "learning_rate", 0.001)

        # If network is not provided, try to instantiate it from config.model_name using registry
        if network is None:
            network = None
            try:
                model_name = getattr(config, "model_name", None)
                if model_name:
                    model_cls = get_model_class(model_name)
                    if model_cls is not None:
                        # try several constructor signatures (best-effort)
                        try:
                            network = model_cls(
                                planes=PLANES,
                                filters=getattr(config, "filters", 48),
                                moves=MOVES,
                                board_size=BOARD_SIZE,
                                num_blocks=getattr(config, "conv_blocks", getattr(config, "num_blocks", 8)),
                                expansion_factor=getattr(config, "expansion_factor", 2)
                            )
                        except TypeError:
                            try:
                                network = model_cls(
                                    planes=PLANES,
                                    filters=getattr(config, "filters", 48),
                                    board_size=BOARD_SIZE,
                                    num_blocks=getattr(config, "conv_blocks", getattr(config, "num_blocks", 8))
                                )
                            except TypeError:
                                try:
                                    network = model_cls(
                                        planes=PLANES,
                                        filters=getattr(config, "filters", 48),
                                        num_blocks=getattr(config, "conv_blocks", getattr(config, "num_blocks", 8))
                                    )
                                except Exception:
                                    network = None
            except Exception:
                network = None

        self.network = network

        # Loss functions
        # Use BCEWithLogitsLoss: accept raw logits from the model and is safe with autocast
        self.criterion_value = nn.BCEWithLogitsLoss()

        # buffer to accumulate validation-step outputs for epoch-level aggregation
        self._val_outputs = []
        # note: on_validation_start will reset this per-epoch

    def forward(self, x):
        return self.network(x)

    def compute_loss(self, policy_pred, value_pred, policy_true, value_true):
        """Calcul de la perte combinée"""
        # Policy loss (categorical cross-entropy)
        eps = 1e-8
        policy_loss = -torch.mean(
            torch.sum(policy_true * torch.log(policy_pred + eps), dim=1)
        )

        # Value loss (binary cross-entropy) — value_pred is raw logits
        value_loss = self.criterion_value(value_pred.squeeze(), value_true)

        # For now use fixed equal weighting of 1.0 for both losses
        total_loss = policy_loss + value_loss

        return total_loss, policy_loss, value_loss

    def compute_metrics(self, policy_pred, value_pred, policy_true, value_true):
        """Calcul des métriques"""
        policy_acc = (
            torch.argmax(policy_pred, dim=1) == torch.argmax(policy_true, dim=1)
        ).float().mean()

        # For metrics compute probabilities from logits
        value_prob = torch.sigmoid(value_pred.squeeze())
        value_mse = torch.mean((value_prob - value_true) ** 2)

        return policy_acc, value_mse

    def training_step(self, batch, batch_idx):
        batch_input, batch_policy, batch_value = batch

        policy_pred, value_pred = self(batch_input)
        total_loss, policy_loss, value_loss = self.compute_loss(
            policy_pred, value_pred, batch_policy, batch_value
        )

        policy_acc, value_mse = self.compute_metrics(
            policy_pred, value_pred, batch_policy, batch_value
        )

        # Logging
        self.log('train/train_total_loss', total_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log('train/train_policy_loss', policy_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log('train/train_value_loss', value_loss, on_step=False, on_epoch=True, prog_bar=False, logger=True)
        self.log('train/train_policy_acc', policy_acc, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log('train/train_value_mse', value_mse, on_step=False, on_epoch=True, prog_bar=False, logger=True)

        return total_loss

    def on_validation_start(self) -> None:
        """Called at beginning of validation epoch: reset buffer."""
        self._val_outputs = []

    def validation_step(self, batch, batch_idx):
        batch_input, batch_policy, batch_value = batch

        policy_pred, value_pred = self(batch_input)
        total_loss, policy_loss, value_loss = self.compute_loss(
            policy_pred, value_pred, batch_policy, batch_value
        )

        policy_acc, value_mse = self.compute_metrics(
            policy_pred, value_pred, batch_policy, batch_value
        )

        # store detached scalars in buffer for epoch aggregation (compatible PL v2)
        def to_float(x):
            try:
                if hasattr(x, 'detach'):
                    x = x.detach()
                return float(x.cpu().mean().item())
            except Exception:
                try:
                    return float(x)
                except Exception:
                    return float('nan')

        self._val_outputs.append({
            'val_total_loss': to_float(total_loss),
            'val_policy_loss': to_float(policy_loss),
            'val_value_loss': to_float(value_loss),
            'val_policy_acc': to_float(policy_acc),
            'val_value_mse': to_float(value_mse)
        })

        # Also log per-step scalars without on_epoch aggregation (we will aggregate ourselves)
        self.log('val/val_total_loss_step', total_loss, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        self.log('val/val_policy_loss_step', policy_loss, on_step=True, on_epoch=False, prog_bar=True, logger=True)
        self.log('val/val_value_loss_step', value_loss, on_step=True, on_epoch=False, prog_bar=False, logger=True)

        # return nothing special (we aggregate in on_validation_epoch_end)
        return None

    def on_validation_epoch_end(self) -> None:
        """Aggregate buffered validation-step results and log epoch-level scalars."""
        if not self._val_outputs:
            # still log NaNs so trainer.callback_metrics has keys (helps Optuna fallback)
            self.log('val/val_policy_loss', float('nan'), on_epoch=True, prog_bar=True)
            self.log('val/val_value_loss', float('nan'), on_epoch=True)
            self.log('val/val_total_loss', float('nan'), on_epoch=True)
            return

        def safe_mean_list(key):
            vals = [d.get(key) for d in self._val_outputs if d.get(key) is not None]
            if not vals:
                return float('nan')
            return float(sum(vals) / len(vals))

        epoch_policy_loss = safe_mean_list('val_policy_loss')
        epoch_value_loss = safe_mean_list('val_value_loss')
        epoch_total_loss = safe_mean_list('val_total_loss')
        epoch_policy_acc = safe_mean_list('val_policy_acc')
        epoch_value_mse = safe_mean_list('val_value_mse')

        # Log aggregated scalars (these will appear in trainer.callback_metrics)
        self.log('val/val_policy_loss', epoch_policy_loss, on_epoch=True, prog_bar=True, logger=True)
        self.log('val/val_value_loss', epoch_value_loss, on_epoch=True, prog_bar=False, logger=True)
        self.log('val/val_total_loss', epoch_total_loss, on_epoch=True, prog_bar=False, logger=True)
        self.log('val/val_policy_acc', epoch_policy_acc, on_epoch=True, prog_bar=True, logger=True)
        self.log('val/val_value_mse', epoch_value_mse, on_epoch=True, prog_bar=False, logger=True)

        # clear buffer
        self._val_outputs = []

    def configure_optimizers(self):
        opt_name = str(getattr(self.config, "optimizer", "adamw")).lower()
        if opt_name == 'sgd':
            optimizer = optim.SGD(
                self.parameters(),
                lr=self.lr,
                momentum=getattr(self.config, 'momentum', 0.9),
                weight_decay=self.config.weight_decay
            )
        elif opt_name == 'rmsprop':
            optimizer = optim.RMSprop(
                self.parameters(),
                lr=self.lr,
                momentum=getattr(self.config, 'momentum', 0.0),
                alpha=getattr(self.config, 'alpha', 0.99),
                weight_decay=self.config.weight_decay
            )
        else:
            # default to AdamW
            optimizer = optim.AdamW(
                self.parameters(),
                lr=self.lr,
                betas=(getattr(self.config, 'beta1', 0.9), getattr(self.config, 'beta2', 0.999)),
                weight_decay=self.config.weight_decay
            )

        # Scheduler: support linear warmup (in epochs) followed by cosine annealing
        t_max = getattr(self.config, 'scheduler_T_max', self.config.epochs)
        # If scheduler_eta_min is None => don't pass eta_min and let PyTorch use its default
        cfg_eta_min = getattr(self.config, 'scheduler_eta_min', None)
        if cfg_eta_min is None:
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, t_max)
            )
        else:
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, t_max),
                eta_min=cfg_eta_min
            )

        warmup_epochs = int(getattr(self.config, 'warmup_steps', 0) or 0)
        if warmup_epochs and warmup_epochs > 0:
            # Linear warmup from 0 to 1 over warmup_epochs
            try:
                linear_warmup = torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.0, total_iters=warmup_epochs
                )
                # Sequence: first linear_warmup, then cosine
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[linear_warmup, cosine],
                    milestones=[warmup_epochs]
                )
            except Exception:
                # Fallback if LinearLR/SequentialLR not available: use cosine only
                scheduler = cosine
        else:
            scheduler = cosine

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "monitor": "val/val_total_loss",
            }}


# ==================== DataModule ====================
class GoDataModule(pl.LightningDataModule):
    """DataModule pour gérer les données du jeu de Go"""

    def __init__(self, input_data, policy_onehot, value, end, groups, config):
        super().__init__()

        self.input_data = input_data
        self.policy_onehot = policy_onehot
        self.value = value
        self.end = end
        self.groups = groups
        self.config = config

        self.train_dataset = None
        self.val_dataset = None

    def prepare_data(self):
        """Cette méthode est appelée une seule fois"""
        pass

    def setup(self, stage=None):
        """Prépare les datasets"""
        input_tensor = torch.from_numpy(self.input_data.transpose(0, 3, 1, 2))
        policy_tensor = torch.from_numpy(self.policy_onehot)
        value_tensor = torch.from_numpy(self.value)

        self.train_dataset = TensorDataset(input_tensor, policy_tensor, value_tensor)
        self.val_dataset = TensorDataset(input_tensor, policy_tensor, value_tensor)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )

    def update_data(self, epoch_num):
        """Met à jour les données avec golois.getBatch"""
        with suppress_output():
            golois.getBatch(
                self.input_data,
                self.policy_onehot,
                self.value,
                self.end,
                self.groups,
                epoch_num * self.config.N
            )
        self.setup()


# ==================== Callbacks ====================
class GoloisCallback(Callback):
    """Callback pour gérer les interactions avec golois"""

    def __init__(self, data_module, input_data, policy_onehot, value, end, config):
        super().__init__()
        self.data_module = data_module
        self.input_data = input_data
        self.policy_onehot = policy_onehot
        self.value = value
        self.end = end
        self.config = config

    def on_train_epoch_start(self, trainer, pl_module):
        """Appelé au début de chaque epoch d'entraînement"""
        epoch = trainer.current_epoch

        # Mettre à jour l'epoch dans le logger
        if hasattr(trainer.logger, '_current_epoch'):
            trainer.logger._current_epoch = epoch

        try:
            with suppress_output():
                golois.getBatch(
                    self.input_data,
                    self.policy_onehot,
                    self.value,
                    self.end,
                    self.data_module.groups,
                    (epoch + 1) * self.config.N
                )
        except Exception as e:
            print(f"⚠️ Erreur golois.getBatch epoch {epoch}: {e}")

        # Mettre à jour le dataloader avec les nouvelles données
        self.data_module.setup()

    def on_validation_epoch_start(self, trainer, pl_module):
        """Appelé au début de chaque epoch de validation"""
        epoch = trainer.current_epoch
        if hasattr(trainer.logger, '_current_epoch'):
            trainer.logger._current_epoch = epoch

        if (epoch + 1) % self.config.val_check == 0:
            # Appel à getValidation AVANT l'évaluation
            with suppress_output():
                golois.getValidation(self.input_data, self.policy_onehot, self.value, self.end)