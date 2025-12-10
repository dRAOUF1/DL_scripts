"""
Script d'entraînement final avec TensorBoard et checkpointing
Peut charger les meilleurs hyperparamètres depuis Optuna
"""

import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_only
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

import golois
import json
import re
from models import (
    MobileGoNetV2, ECAGoNet, HybridGoNet,
    GoResNet, SEGoNet, GhostGoNet, GoNetwork,
    MiniResGoNetCompact, get_model_class
)
from training_helpers import (
    GoLightningModel,
    GoDataModule,
    GoloisCallback,
    suppress_output
)
from config import TrainingConfig, load_best_params_from_optuna, PLANES, MOVES, BOARD_SIZE


# ==================== Custom TensorBoard Logger ====================
class CustomTensorBoardLogger(TensorBoardLogger):
    """Logger TensorBoard personnalisé avec gestion des hyperparamètres, graphe et histogrammes"""

    def __init__(self, save_dir, name="default", version=None, default_hp_metric=False,
                 log_graph=True, dummy_input=None, log_histograms=True, histogram_freq=1, **kwargs):
        super().__init__(save_dir, name=name, version=version, default_hp_metric=default_hp_metric, **kwargs)
        self.hparams_logged = False
        self.hparams_to_log = {}
        self.final_metrics = {}

        # Configuration pour graphe et histogrammes
        self._log_graph = log_graph
        self.dummy_input = dummy_input
        self._log_histograms = log_histograms
        self.histogram_freq = histogram_freq
        self.graph_logged = False
        self._model_ref = None
        self._current_epoch = 0

    def set_hparams(self, hparams_dict):
        """Définir les hyperparamètres à logger"""
        self.hparams_to_log = hparams_dict

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        """Override pour logger avec l'epoch au lieu du step"""
        for key, value in metrics.items():
            if hasattr(value, 'item'):
                value = value.item()
            else:
                value = float(value)

            self.experiment.add_scalar(key, value, global_step=self._current_epoch)

        # Mettre à jour les métriques finales pour hparams
        if 'val/val_policy_acc' in metrics:
            self.final_metrics['hparam/accuracy'] = metrics['val/val_policy_acc']

    @rank_zero_only
    def log_model_graph(self, model):
        """Logger le graphe du modèle"""
        if self.graph_logged or not self._log_graph:
            return

        try:
            self._model_ref = model
            input_sample = self.dummy_input

            if input_sample is None:
                print("Impossible de créer un input d'exemple pour le graphe")
                return

            device = next(model.parameters()).device
            input_sample = input_sample.to(device)

            was_training = model.training
            model.eval()

            with torch.no_grad():
                self.experiment.add_graph(model, input_sample)

            if was_training:
                model.train()

            self.graph_logged = True

        except Exception as e:
            print(f"Erreur lors du logging du graphe: {e}")

    @rank_zero_only
    def log_model_histograms(self, model, global_step=None):
        """Logger les histogrammes des poids et gradients"""
        if not self._log_histograms:
            return

        if global_step is None:
            global_step = self._current_epoch

        if global_step % self.histogram_freq != 0:
            return

        if self.experiment is None:
            return

        try:
            total_grad_norm = 0.0

            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue

                self.experiment.add_histogram(
                    f'weights/{name}',
                    param.data.cpu(),
                    global_step=global_step
                )

                if param.grad is not None:
                    self.experiment.add_histogram(
                        f'gradients/{name}',
                        param.grad.data.cpu(),
                        global_step=global_step
                    )

                    grad_norm = param.grad.data.norm(2).item()
                    self.experiment.add_scalar(
                        f'gradient_norms/{name}',
                        grad_norm,
                        global_step=global_step
                    )
                    total_grad_norm += grad_norm ** 2

            if total_grad_norm > 0:
                total_grad_norm = (total_grad_norm ** 0.5)
                self.experiment.add_scalar(
                    'gradient_norms/total',
                    total_grad_norm,
                    global_step=global_step
                )

        except Exception as e:
            print(f"Erreur lors du logging des histogrammes: {e}")

    def watch_model(self, model):
        """Enregistrer le modèle à surveiller"""
        self._model_ref = model

    @rank_zero_only
    def log_final_hyperparams(self):
        """Logger les hyperparamètres avec les métriques finales"""
        if self.hparams_logged:
            return

        if not self.hparams_to_log or not self.final_metrics:
            return

        metrics_dict = {}
        for key, value in self.final_metrics.items():
            if hasattr(value, 'item'):
                metrics_dict[key] = value.item()
            else:
                metrics_dict[key] = float(value)

        try:
            self.experiment.add_hparams(
                hparam_dict=self.hparams_to_log,
                metric_dict=metrics_dict,
                run_name="."
            )
            self.hparams_logged = True
        except Exception as e:
            print(f"Erreur lors du logging des hyperparamètres: {e}")

    @rank_zero_only
    def finalize(self, status):
        """Logger les derniers histogrammes et hparams"""
        if self._model_ref is not None and self._log_histograms:
            self.log_model_histograms(self._model_ref, self._current_epoch)

        if not self.hparams_logged:
            self.log_final_hyperparams()

        super().finalize(status)


class TensorBoardGraphCallback(Callback):
    """Callback pour logger le graphe et les histogrammes"""

    def __init__(self, logger):
        super().__init__()
        self.logger = logger
        self.graph_logged = False

    def on_train_start(self, trainer, pl_module):
        """Logger le graphe au début de l'entraînement"""
        if not self.graph_logged and hasattr(self.logger, 'log_model_graph'):
            self.logger.log_model_graph(pl_module.network)
            self.logger.watch_model(pl_module.network)
            self.graph_logged = True

    def on_after_backward(self, trainer, pl_module):
        """Appelé après le backward, quand les gradients sont disponibles"""
        epoch = trainer.current_epoch

        # Logger seulement à la fin de chaque epoch
        if trainer.global_step % trainer.num_training_batches != 0:
            return

        if not hasattr(self.logger, 'experiment'):
            return

        try:
            total_grad_norm = 0.0

            for name, param in pl_module.network.named_parameters():
                if not param.requires_grad:
                    continue

                self.logger.experiment.add_histogram(
                    f'weights/{name}',
                    param.data.cpu(),
                    global_step=epoch
                )

                if param.grad is not None:
                    self.logger.experiment.add_histogram(
                        f'gradients/{name}',
                        param.grad.data.cpu(),
                        global_step=epoch
                    )

                    grad_norm = param.grad.data.norm(2).item()
                    self.logger.experiment.add_scalar(
                        f'gradient_norms/{name}',
                        grad_norm,
                        global_step=epoch
                    )
                    total_grad_norm += grad_norm ** 2

            if total_grad_norm > 0:
                total_grad_norm = (total_grad_norm ** 0.5)
                self.logger.experiment.add_scalar(
                    'gradient_norms/total',
                    total_grad_norm,
                    global_step=epoch
                )

        except Exception as e:
            print(f"Erreur lors du logging: {e}")


class SimpleCheckpointCallback(Callback):
    """
    Sauvegarde un checkpoint minimal et atomique contenant:
      - epoch
      - training_config (dict)
      - network_state_dict (CPU tensors)

    Le nom du fichier inclut maintenant: <model>_<arch_run_short>_epoch{epoch:04d}.pt
    """
    def __init__(self, checkpoint_dir: str, run_id: str | None = None):
        super().__init__()
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # run_id is typically config.get_arch_short_name()
        self.run_id = run_id

    def on_validation_end(self, trainer, pl_module):
        epoch = int(trainer.current_epoch)
        if self.run_id:
            ckpt_name = f"{pl_module.config.model_name}_{self.run_id}_epoch{epoch:04d}.pt"
        else:
            ckpt_name = f"simple_checkpoint_epoch{epoch:04d}.pt"
        target = self.checkpoint_dir / ckpt_name

        # build payload
        payload = {
            'epoch': epoch,
            'training_config': pl_module.config.to_dict() if hasattr(pl_module, 'config') else {},
            'network_state_dict': {k: v.cpu() for k, v in pl_module.network.state_dict().items()} if hasattr(pl_module, 'network') and pl_module.network is not None else {}
        }

        tmp = target.with_suffix('.tmp')
        try:
            torch.save(payload, str(tmp))
            tmp.replace(target)
            latest = self.checkpoint_dir / "simple_checkpoint_latest.pt"
            try:
                if latest.exists():
                    latest.unlink()
                target.copy(latest)
            except Exception:
                pass
            print(f"💾 Simple checkpoint saved: {target}")
        except Exception as e:
            print(f"⚠️ Failed to save simple checkpoint {target}: {e}")


# ==================== Training Function ====================
def train(config: TrainingConfig, use_fp16: bool = False):
    """
    Fonction principale d'entraînement
    
    Args:
        config: Configuration d'entraînement
    """
    
    # Afficher la configuration
    config.print_config()
    if use_fp16:
        print("⚡ FP16 requested: trainer will use precision=16 if a GPU is available")
    
    # Préparer les données
    print("📊 Préparation des données...")
    
    input_data = np.random.randint(2, size=(config.N, BOARD_SIZE, BOARD_SIZE, PLANES)).astype('float32')
    
    policy = np.random.randint(MOVES, size=(config.N,))
    policy_onehot = np.zeros((config.N, MOVES), dtype='float32')
    policy_onehot[np.arange(config.N), policy] = 1
    
    value = np.random.randint(2, size=(config.N,)).astype('float32')
    end = np.random.randint(2, size=(config.N, 19, 19, 2)).astype('float32')
    groups = np.zeros((config.N, 19, 19, 1), dtype='float32')
    
    # Validation initiale — tenter la validation golois et continuer si erreur
    try:
        with suppress_output():
            golois.getValidation(input_data, policy_onehot, value, end)
        print("✅ Validation initiale golois réussie")
    except Exception as e:
        print(f"⚠️ Erreur lors de la validation golois: {e}")
        print("Continuation sans validation initiale...")
    
    # DataModule
    data_module = GoDataModule(input_data, policy_onehot, value, end, groups, config)
    data_module.setup()
    
    # Créer le modèle (dérivé uniquement depuis config)
    print(f"🧠 Création du modèle: {config.model_name}")
    model_class = get_model_class(config.model_name)
    if model_class is None:
        raise ValueError(f"Model inconnu dans la config: {config.model_name}. Vérifiez MODEL_REGISTRY dans models.py")

    # compute arch run names early so we can include them in checkpoint filenames
    arch_run_full = config.get_arch_run_name()          # keep full run name for config saving
    arch_run_short = config.get_arch_short_name()       # used as version for TensorBoard logs and filenames
    if use_fp16:
        arch_run_short = f"{arch_run_short}_fp16"
        arch_run_full = f"{arch_run_full}_fp16"

    try:
        net = model_class(
            planes=PLANES,
            filters=config.filters,
            moves=MOVES,
            board_size=BOARD_SIZE,
            num_blocks=getattr(config, 'conv_blocks', getattr(config, 'num_blocks', 8)),
            expansion_factor=getattr(config, 'expansion_factor', 2)
        )
    except TypeError:
        try:
            net = model_class(
                planes=PLANES,
                filters=config.filters,
                board_size=BOARD_SIZE,
                num_blocks=getattr(config, 'conv_blocks', getattr(config, 'num_blocks', 8))
            )
        except TypeError:
            net = model_class(
                planes=PLANES,
                filters=config.filters,
                num_blocks=getattr(config, 'conv_blocks', getattr(config, 'num_blocks', 8))
            )
    
    # Compter les paramètres
    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"📈 Nombre de paramètres: {total_params:,}")
    
    model = GoLightningModel(config, net)
    
    # Callbacks
    golois_callback = GoloisCallback(data_module, input_data, policy_onehot, value, end, config)

    # ModelCheckpoint filename now includes model name + arch_short + epoch
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.checkpoint_dir,
        filename=f'{config.model_name}_{arch_run_short}' + '_{epoch:02d}',
        every_n_epochs=config.val_check,
        save_top_k=config.save_top_k,
        monitor='val/val_total_loss',
        mode='min',
        save_last=True,
        verbose=True
    )

    # Pass arch_run_short to SimpleCheckpointCallback to include same info
    simple_ckpt_cb = SimpleCheckpointCallback(config.checkpoint_dir, run_id=arch_run_short)  # <- updated instantiation

    # Logger TensorBoard
    # Structure des logs: logs/{architecture}/{architecture_short} (short includes f{filters}_b{blocks})
    arch_run_full = config.get_arch_run_name()          # keep full run name for config saving
    arch_run_short = config.get_arch_short_name()       # used as version for TensorBoard logs
    # append indicator for mixed precision to log names when requested
    if use_fp16:
        arch_run_short = f"{arch_run_short}_fp16"
        arch_run_full = f"{arch_run_full}_fp16"
    logger = CustomTensorBoardLogger(
        save_dir=config.log_dir,
        name=config.model_name,               # logs/<save_dir>/<name>/<version>
        version=arch_run_short,               # => logs/{log_dir}/{model_name}/{model_f{filters}_b{blocks}}
        default_hp_metric=False,
        log_graph=True,
        dummy_input=torch.randn(1, PLANES, BOARD_SIZE, BOARD_SIZE),
        log_histograms=True,
        histogram_freq=1
    )
    
    logger.set_hparams({
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "filters": config.filters,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "conv_blocks": config.conv_blocks,
        "model": config.model_name,
    })
    
    tensorboard_graph_callback = TensorBoardGraphCallback(logger)
    
    # Trainer
    print(f"🚀 Démarrage de l'entraînement...")
    # Determine precision: use 16-bit only if requested and GPU is available
    precision_value = 16 if (use_fp16 and torch.cuda.is_available()) else 32
    if use_fp16 and not torch.cuda.is_available():
        print("⚠️ FP16 demandé mais aucun GPU détecté — entraînement en FP32")

    # Build trainer kwargs without deprecated amp_backend argument.
    # choose accelerator/devices explicitly so we use the configured gpu_id
    if torch.cuda.is_available():
        accelerator = 'gpu'
        devices = [int(config.gpu_id)]
    else:
        accelerator = 'cpu'
        devices = 1

    trainer_kwargs = dict(
        max_epochs=config.epochs,
        callbacks=[golois_callback, checkpoint_callback, tensorboard_graph_callback, simple_ckpt_cb],  # add simple_ckpt_cb
        enable_progress_bar=True,
        enable_model_summary=True,
        accelerator=accelerator,
        devices=devices,
        logger=logger,
        enable_checkpointing=True,
        check_val_every_n_epoch=config.val_check,
        num_sanity_val_steps=0,
        deterministic=True,
        precision=precision_value
    )

    trainer = pl.Trainer(**trainer_kwargs)

    # Entraînement
    trainer.fit(model, data_module)

    # Sauvegarde finale
    final_model_path = Path(config.checkpoint_dir) / f'{config.model_name}_final.pth'
    torch.save(net.state_dict(), final_model_path)
    print(f"💾 Modèle final sauvegardé: {final_model_path}")

    # Sauvegarder la config (chemin cohérent avec la structure de logs, use full run name)
    config_path = Path(config.log_dir) / config.model_name / arch_run_full / "config.json"
    config.to_json(config_path)

    print(f"\n✅ Entraînement terminé!")
    print(f"📊 TensorBoard: tensorboard --logdir={config.log_dir}")
    print(f"📁 Logs: {Path(config.log_dir) / config.model_name / arch_run_full}")


# ==================== Main ====================
def main():
    """Point d'entrée principal minimal: se base uniquement sur la config JSON (optionnel)"""
    import argparse

    parser = argparse.ArgumentParser(description="Entraînement final du modèle Go (basé uniquement sur la config)")
    parser.add_argument('--config', type=str, default=None,
                        help='Chemin vers un fichier JSON de configuration (optionnel)')
    parser.add_argument('--fp16', action='store_true', help='Activer mixed precision (fp16) si GPU disponible (test)')
    args = parser.parse_args()
 
    # Charger la config ou utiliser les valeurs par défaut
    # Priorité : --config > configs/training.yaml (si présent) > valeurs par défaut
    default_yaml = Path("configs/training.yaml")
    if args.config:
        # Accept JSON or YAML if PyYAML available
        if args.config.endswith(('.yml', '.yaml')):
            try:
                config = TrainingConfig.from_yaml(args.config)
                print(f"📄 Configuration YAML chargée depuis: {args.config}")
            except Exception as e:
                print(f"⚠️ Erreur chargement YAML ({args.config}): {e}. Essai JSON.")
                config = TrainingConfig.from_json(args.config)
                print(f"📄 Configuration JSON chargée depuis: {args.config}")
        else:
            config = TrainingConfig.from_json(args.config)
            print(f"📄 Configuration chargée depuis: {args.config}")
    elif default_yaml.exists():
        try:
            config = TrainingConfig.from_yaml(str(default_yaml))
            print(f"📄 Configuration YAML chargée depuis: {default_yaml}")
        except Exception as e:
            print(f"⚠️ Erreur chargement YAML par défaut ({default_yaml}): {e}. Utilisation des valeurs par défaut.")
            config = TrainingConfig()
    else:
        config = TrainingConfig()
        print("⚙️ Utilisation de la configuration par défaut")

    # Tentative automatique d'application des BEST_PARAMS Optuna :
    # 1) si load_optuna_dir est présent dans la config YAML -> l'utiliser
    # 2) sinon, chercher dans le dossier optuna_logs le run le plus récent correspondant à l'architecture
    applied_optuna = False
    if getattr(config, "load_optuna_dir", None):
        try:
            print(f"🔍 Chargement automatique des BEST_PARAMS depuis (config.load_optuna_dir): {config.load_optuna_dir}")
            config = load_best_params_from_optuna(config.load_optuna_dir, config)
            applied_optuna = True
            print("🔁 BEST_PARAMS appliqués depuis la config YAML :")
            config.print_config()
        except Exception as e:
            print(f"⚠️ Échec du chargement automatique Optuna ({config.load_optuna_dir}): {e}")

    if not applied_optuna:
        optuna_root = Path("optuna_logs")
        candidates = []
        if optuna_root.exists() and optuna_root.is_dir():
            # Inspect immediate children for runs
            for p in optuna_root.iterdir():
                if not p.is_dir():
                    continue
                # prefer directories that contain best_params.py or study.pkl or base_config.json
                has_best = (p / "best_params.py").exists() or (p / "study.pkl").exists() or (p / "base_config.json").exists()
                if not has_best:
                    continue
                # try to read base_config.json if present and match fields
                matched = False
                bc_path = p / "base_config.json"
                if bc_path.exists():
                    try:
                        with open(bc_path, 'r') as f:
                            bc = json.load(f)
                        if (bc.get("model_name") == config.model_name and
                            int(bc.get("filters", -1)) == int(config.filters) and
                            int(bc.get("conv_blocks", bc.get("num_blocks", -1))) == int(config.conv_blocks)):
                            candidates.append((p, p.stat().st_mtime))
                            matched = True
                    except Exception:
                        pass
                if matched:
                    continue

                # fallback: try parse folder name like Model_f48_b8 or Model_f48_b8_lr..._bs...
                m = re.search(rf"({re.escape(config.model_name)})[_-]f(\d+)[_-]b(\d+)", p.name)
                if m:
                    f_in_name = int(m.group(2))
                    b_in_name = int(m.group(3))
                    if f_in_name == int(config.filters) and b_in_name == int(config.conv_blocks):
                        candidates.append((p, p.stat().st_mtime))
                        continue

            # choose best candidate (prefer exact base_config matches thanks to load above)
            if candidates:
                # sort by mtime descending
                candidates.sort(key=lambda x: x[1], reverse=True)
                chosen = candidates[0][0]
                try:
                    print(f"🔎 Found matching Optuna run: {chosen}  -> loading BEST_PARAMS")
                    config = load_best_params_from_optuna(str(chosen), config)
                    print("🔁 BEST_PARAMS appliqués depuis le run optuna découvert :")
                    config.print_config()
                    applied_optuna = True
                except Exception as e:
                    print(f"⚠️ Impossible de charger BEST_PARAMS depuis {chosen}: {e}")
            else:
                # last resort: take most recent run that has best_params.py even if not matching
                recent = None
                recent_mtime = 0
                for p in optuna_root.iterdir():
                    if not p.is_dir():
                        continue
                    if (p / "best_params.py").exists() or (p / "study.pkl").exists():
                        mtime = p.stat().st_mtime
                        if mtime > recent_mtime:
                            recent = p
                            recent_mtime = mtime
                if recent:
                    try:
                        print(f"⚠️ Aucun run strictement matching trouvé — tentative avec le run le plus récent: {recent}")
                        config = load_best_params_from_optuna(str(recent), config)
                        print("🔁 BEST_PARAMS appliqués depuis le run optuna le plus récent :")
                        config.print_config()
                        applied_optuna = True
                    except Exception as e:
                        print(f"⚠️ Échec du chargement BEST_PARAMS depuis {recent}: {e}")
                else:
                    print("ℹ️ Aucun run Optuna détecté dans optuna_logs.")
        else:
            print(f"ℹ️ Dossier optuna_logs introuvable (cherché: {optuna_root}).")
 
    # Configurer le GPU selon la config (si disponible)
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(config.gpu_id)
            print(f"🎮 Utilisation du GPU {config.gpu_id}: {torch.cuda.get_device_name(config.gpu_id)}\n")
        else:
            print("⚠️ Aucun GPU détecté, utilisation du CPU\n")
    except Exception as e:
        print(f"⚠️ Impossible de configurer le GPU: {e}")
 
    # Lancer l'entraînement (la fonction train déduit tout depuis config)
    train(config, use_fp16=args.fp16)


if __name__ == "__main__":
    # Supprimer les warnings
    warnings.filterwarnings("ignore")
    
    # Seed pour reproductibilité
    pl.seed_everything(42, workers=True)
    
    # Lancer l'entraînement
    main()