"""
Script d'optimisation des hyperparamètres avec Optuna
Sauvegarde automatique de la study et des visualisations
"""

import os
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import TensorDataset, DataLoader

import optuna
# visualizations removed from optimize.py (use the notebook to visualize studies)

import golois
from models import MobileGoNetV2, ECAGoNet, HybridGoNet, GoResNet, SEGoNet, GhostGoNet, get_model_class
from training_helpers import (
    GoLightningModel,
    GoDataModule,
    GoloisCallback,
    suppress_optuna_spam,
    suppress_output
)
from config import TrainingConfig, OptunaConfig, PLANES, MOVES, BOARD_SIZE


class OptunaOptimizer:
    """Gestionnaire d'optimisation avec Optuna"""
    
    def __init__(self, 
                 base_config: TrainingConfig,
                 optuna_config: OptunaConfig,
                 model_class=None):
        """
        Args:
            base_config: Configuration de base pour l'entraînement
            optuna_config: Configuration spécifique Optuna
            model_class: Classe du modèle à utiliser
        """
        self.base_config = base_config
        self.optuna_config = optuna_config
        self.model_class = model_class or MobileGoNetV2

        # Ensure study/log name uses the actual model class name (keeps optimize/train consistent)
        # and update the base_config.model_name so saved base_config.json matches the run.
        try:
            resolved_model_name = self.model_class.__name__
        except Exception:
            resolved_model_name = str(self.base_config.model_name)
        # synchronize config name with chosen class
        self.base_config.model_name = resolved_model_name

        # Derive study name from TrainingConfig helper (now uses the updated model_name)
        try:
            self.study_name = self.base_config.get_arch_short_name()
        except Exception:
            # Fallback to conservative manual construction if helper missing
            model = str(self.base_config.model_name)
            filters = int(getattr(self.base_config, "filters", 0))
            conv_blocks = int(getattr(self.base_config, "conv_blocks", getattr(self.base_config, "num_blocks", 0)))
            lr = float(getattr(self.base_config, "learning_rate", 0.0))
            bs = int(getattr(self.base_config, "batch_size", 0))
            self.study_name = f"{model}_f{filters}_b{conv_blocks}_lr{lr:.2e}_bs{bs}"
        print(f"ℹ️ Optuna study_name (derived): {self.study_name}")
        
        # Créer le répertoire de logs avec timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # run_dir includes the study_name (arch + arch-hparams) and timestamp
        self.run_dir = Path(optuna_config.optuna_log_dir) / f"{self.study_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Chemins pour sauvegardes
        self.study_path = self.run_dir / "study.pkl"
        self.plots_dir = self.run_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)
        
        # Sauvegarder les configs
        base_config.to_json(self.run_dir / "base_config.json")
        with open(self.run_dir / "optuna_config.json", 'w') as f:
            json.dump(optuna_config.to_dict(), f, indent=2)
        
        # Préparer les données globales
        self.input_data, self.policy_onehot, self.value, self.end, self.groups = self._prepare_data()
        
        print(f"📁 Logs seront sauvegardés dans: {self.run_dir}")
    
    def _prepare_data(self):
        """Prépare les données d'entraînement"""
        config = self.base_config
        
        input_data = np.random.randint(2, size=(config.N, BOARD_SIZE, BOARD_SIZE, PLANES)).astype('float32')
        
        policy = np.random.randint(MOVES, size=(config.N,))
        policy_onehot = np.zeros((config.N, MOVES), dtype='float32')
        policy_onehot[np.arange(config.N), policy] = 1
        
        value = np.random.randint(2, size=(config.N,)).astype('float32')
        end = np.random.randint(2, size=(config.N, 19, 19, 2)).astype('float32')
        groups = np.zeros((config.N, 19, 19, 1), dtype='float32')
        
        # Validation initiale (avec gestion d'erreur)
        try:
            with suppress_output():
                golois.getValidation(input_data, policy_onehot, value, end)
            print("✅ Validation initiale golois réussie")
        except Exception as e:
            print(f"⚠️ Erreur lors de la validation golois: {e}")
            print("Continuation sans validation initiale...")
        
        return input_data, policy_onehot, value, end, groups
    
    def _get_val_loss_from_trainer(self, trainer, model, data_module, trial_number):
        """
        Récupère strictement 'val/val_total_loss' après trainer.fit.
        Retourne float (val_total_loss) ou inf si absent.
        """
        metrics = getattr(trainer, "callback_metrics", {}) or {}

        def to_float(x):
            try:
                if hasattr(x, "detach"):
                    x = x.detach()
                if hasattr(x, "cpu"):
                    x = x.cpu()
                if hasattr(x, "item"):
                    return float(x.item())
                return float(x)
            except Exception:
                return None

        if 'val/val_total_loss' in metrics:
            val = to_float(metrics['val/val_total_loss'])
            if val is not None:
                return val

        # fallback to validate() -> inspect only 'val/val_total_loss'
        try:
            val_outputs = trainer.validate(model, datamodule=data_module, verbose=False)
            if isinstance(val_outputs, dict):
                val_outputs = [val_outputs]
            if isinstance(val_outputs, (list, tuple)):
                for out in val_outputs:
                    if not isinstance(out, dict):
                        continue
                    if 'val/val_total_loss' in out:
                        v = to_float(out['val/val_total_loss'])
                        if v is not None:
                            return v
        except Exception as e:
            print(f"⚠️ Trial {trial_number}: validate() fallback failed: {e}")

        return float('inf')

    def objective(self, trial: optuna.Trial) -> float:
        """
        Fonction objectif pour Optuna (mono-objective)
        Retourne la validation total loss (val/val_total_loss) à minimiser.
        """
        
        # Créer une copie de la config de base pour ce trial
        trial_config = TrainingConfig(**self.base_config.to_dict())
        
        # 1. Suggérer les hyperparamètres obligatoires
        lr = trial.suggest_float(
            'learning_rate',
            self.optuna_config.lr_min,
            self.optuna_config.lr_max,
            log=True
        )
        weight_decay = trial.suggest_float(
            'weight_decay',
            self.optuna_config.weight_decay_min,
            self.optuna_config.weight_decay_max,
            log=True
        )
        # optimizer choice + optimizer-specific hyperparameters
        optimizer_name = trial.suggest_categorical('optimizer', ['adamw', 'sgd', 'rmsprop'])
        if optimizer_name in ('sgd', 'rmsprop'):
            momentum_val = trial.suggest_float('momentum', 0.0, 0.99)
        else:
            momentum_val = getattr(self.base_config, 'momentum', 0.9)
        if optimizer_name == 'adamw':
            beta1_val = trial.suggest_float('beta1', 0.8, 0.99)
            beta2_val = trial.suggest_float('beta2', 0.9, 0.9999)
        else:
            beta1_val = getattr(self.base_config, 'beta1', 0.9)
            beta2_val = getattr(self.base_config, 'beta2', 0.999)
        if optimizer_name == 'rmsprop':
            alpha_val = trial.suggest_float('alpha', 0.5, 0.999)
        else:
            alpha_val = getattr(self.base_config, 'alpha', 0.99)

        # Warmup: suggest a ratio
        warmup_ratio = trial.suggest_float('warmup_ratio', 0.05, 0.1)
        warmup_epochs = int(max(0, round(warmup_ratio * self.optuna_config.optimize_epochs)))
        if warmup_ratio > 0 and warmup_epochs == 0:
            warmup_epochs = 1

        # Loss weighting terms (both in (0,1))
        weight_policy = 1.0
        weight_value = 1.0

        # Mettre à jour la config (ne pas forcer scheduler_eta_min -> laisser la valeur par défaut de TrainingConfig)
        trial_config.learning_rate = lr
        trial_config.weight_decay = weight_decay
        trial_config.optimizer = optimizer_name
        trial_config.momentum = momentum_val
        trial_config.beta1 = beta1_val
        trial_config.beta2 = beta2_val
        trial_config.alpha = alpha_val
        trial_config.warmup_ratio = warmup_ratio
        trial_config.warmup_steps = warmup_epochs
        trial_config.weight_policy = weight_policy
        trial_config.weight_value = weight_value
        trial_config.epochs = self.optuna_config.optimize_epochs
        trial_config.scheduler_T_max = self.optuna_config.optimize_epochs

        # Apply Optuna-wide validation frequency (number of epochs between validations)
        # If optuna_config.val_check is set it overrides the base training config for trials.
        try:
            trial_config.val_check = int(getattr(self.optuna_config, "val_check", trial_config.val_check))
        except Exception:
            # keep original if conversion fails
            pass
        
        # 2. No optional architecture tuning here: filters/conv_blocks are taken from base_config.
        # If you want batch_size tuning, enable and implement a dedicated option.
        
        # 3. Initialiser le DataModule
        data_module = GoDataModule(
            self.input_data, 
            self.policy_onehot, 
            self.value, 
            self.end, 
            self.groups, 
            trial_config
        )
        
        # 4. Créer le modèle
        try:
            # Essayer avec l'interface complète (MobileNet, GoNetwork)
            net = self.model_class(
                planes=PLANES,
                filters=trial_config.filters,
                moves=MOVES,
                board_size=BOARD_SIZE,
                num_blocks=trial_config.conv_blocks,
                expansion_factor=trial_config.expansion_factor
            )
        except TypeError:
            try:
                # Interface simplifiée (ECA, SE, Ghost, Hybrid, ResNet)
                net = self.model_class(
                    planes=PLANES,
                    filters=trial_config.filters,
                    board_size=BOARD_SIZE,
                    num_blocks=trial_config.conv_blocks
                )
            except TypeError:
                # Interface minimale
                net = self.model_class(
                    planes=PLANES,
                    filters=trial_config.filters,
                    num_blocks=trial_config.conv_blocks
                )
        
        model = GoLightningModel(trial_config, net)
        
        # 5. Callback Golois
        golois_callback = GoloisCallback(
            data_module, 
            self.input_data, 
            self.policy_onehot, 
            self.value, 
            self.end, 
            trial_config
        )
        
        # === Insert: Optuna pruning callback for Lightning ===
        import optuna.exceptions

        class OptunaPruningCallback(pl.Callback):
            """Callback Lightning qui rapporte la métrique de validation à Optuna et prune si besoin (mono‑objectif)."""
            def __init__(self, trial: optuna.Trial, monitor: str = 'val/val_total_loss'):
                self.trial = trial
                self.monitor = monitor

            def on_validation_end(self, trainer, pl_module):
                metrics = getattr(trainer, "callback_metrics", {}) or {}
                if self.monitor not in metrics:
                    return
                val = metrics[self.monitor]
                if hasattr(val, 'item'):
                    try:
                        val = val.item()
                    except Exception:
                        try:
                            val = float(val)
                        except Exception:
                            return
                step = trainer.current_epoch
                try:
                    self.trial.report(val, step=step)
                except Exception:
                    pass
                try:
                    if self.trial.should_prune():
                        raise optuna.exceptions.TrialPruned(f"Trial pruned at step {step} with {self.monitor}={val}")
                except optuna.exceptions.TrialPruned:
                    raise
                except Exception:
                    return

        # prepare pruning callback and trainer (no logger)
        pruning_cb = OptunaPruningCallback(trial, monitor='val/val_total_loss')
        
        # choose accelerator/devices explicitly so we use the configured gpu_id for this trial
        if torch.cuda.is_available():
            accelerator = 'gpu'
            devices = [int(trial_config.gpu_id)]
        else:
            accelerator = 'cpu'
            devices = 1

        trainer = pl.Trainer(
            max_epochs=trial_config.epochs,
            callbacks=[golois_callback, pruning_cb],
            accelerator=accelerator,
            devices=devices,  # explicit device selection
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            check_val_every_n_epoch=trial_config.val_check,
            num_sanity_val_steps=0,
            deterministic=True,
            enable_checkpointing=False
        )
        
        try:
            # 7. Entraînement
            with suppress_optuna_spam():
                trainer.fit(model, data_module)
            
            # 8. Récupérer la métrique total loss (robuste)
            loss_value = self._get_val_loss_from_trainer(trainer, model, data_module, trial.number)
            import math
            if not math.isfinite(loss_value):
                try:
                    (self.run_dir / f"trial_{trial.number}_error.log").write_text(
                        f"Non-finite validation loss: {loss_value}\nparams: {trial.params}"
                    )
                except Exception:
                    pass
                print(f"⚠️ Trial {trial.number}: non-finite validation loss -> penalizing with large finite value")
                loss_value = 1e6
            else:
                print(f"✅ Trial {trial.number}: val_total_loss = {loss_value:.6f}")
            return float(loss_value)
        
        except optuna.exceptions.TrialPruned as tp:
            print(f"⏸️ Trial {trial.number} pruned: {tp}")
            raise
        except Exception as e:
            print(f"❌ Trial {trial.number} échoué: {e}")
            # log traceback
            import traceback
            try:
                (self.run_dir / f"trial_{trial.number}_exception.log").write_text(traceback.format_exc())
            except Exception:
                pass
            # penalize with large finite value
            return 1e6
        finally:
             # Cleanup memory
             try:
                 del model, net, trainer, data_module
             except Exception:
                 pass
             torch.cuda.empty_cache()
    
    def save_study(self, study: optuna.Study):
        """Sauvegarde la study Optuna"""
        import joblib
        joblib.dump(study, self.study_path)
        print(f"💾 Study sauvegardée: {self.study_path}")
    
    def save_study_info(self, study: optuna.Study):
        """Sauvegarde les informations de la study en JSON (mono-objective)"""
        info = {
            "study_name": self.study_name,
            "n_trials": len(study.trials),
            "model_class": self.model_class.__name__,
            "timestamp": datetime.now().isoformat()
        }
        try:
            bt = study.best_trial
            info['best_trial'] = {
                "number": bt.number,
                "value": getattr(bt, "value", None),
                "params": bt.params
            }
        except Exception:
            info['best_trial'] = None
        info_path = self.run_dir / "study_info.json"
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"📄 Infos sauvegardées: {info_path}")

    def save_best_params(self, study: optuna.Study):
        """Sauvegarde les meilleurs paramètres dans un fichier Python"""
        best_params_path = self.run_dir / "best_params.py"
        with open(best_params_path, 'w') as f:
            f.write("# Meilleurs hyperparamètres trouvés par Optuna\n")
            f.write(f"# Study: {self.study_name}\n")
            try:
                bt = study.best_trial
                f.write(f"# Best value: {bt.value:.6f}\n\n")
                f.write("BEST_PARAMS = {\n")
                for key, value in bt.params.items():
                    f.write(f"    {repr(key)}: {repr(value)},\n")
                f.write("}\n")
            except Exception:
                f.write("# BEST_PARAMS unavailable\n")
        print(f"🎯 Meilleurs params sauvegardés: {best_params_path}")
    
    # generate_plots removed: visualizations are produced in a separate notebook

    def save_trials_dataframe(self, study: optuna.Study):
        """Sauvegarde le DataFrame des trials en CSV"""
        df = study.trials_dataframe()
        csv_path = self.run_dir / "trials.csv"
        df.to_csv(csv_path, index=False)
        print(f"📊 Trials CSV sauvegardé: {csv_path}")
    
    def run(self):
        """Lance l'optimisation complète (micro-only)"""
        print(f"\n{'='*60}")
        print(f"🚀 Démarrage de l'optimisation Optuna (micro-only)")
        print(f"{'='*60}")
        print(f"Study: {self.study_name}")
        print(f"Modèle: {self.model_class.__name__}")
        print(f"Trials: {self.optuna_config.n_trials}")
        print(f"Epochs par trial: {self.optuna_config.optimize_epochs}")
        print(f"Logs: {self.run_dir}")
        print(f"{'='*60}\n")
        
        # Créer et exécuter l'étude micro (hyperparamètres) avec Hyperband pruning
        pruner = optuna.pruners.HyperbandPruner()
        study = optuna.create_study(
            study_name=self.study_name,
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=pruner
        )
        with suppress_optuna_spam():
            study.optimize(self.objective, n_trials=self.optuna_config.n_trials, show_progress_bar=True)
        
        # Afficher les résultats (mono-objective)
        print(f"\n{'='*60}")
        print("🎉 Optimisation terminée !")
        print(f"{'='*60}")
        try:
            bt = study.best_trial
            print(f"📈 Meilleur trial: #{bt.number}")
            print(f"📉 Meilleure métrique: {bt.value:.6f}")
            print("\n🎯 Meilleurs paramètres:")
            for key, value in bt.params.items():
                print(f"  • {key}: {value}")
        except Exception:
            print("ℹ️ Aucun meilleur trial identifiable (study vide ou erreur)")
        print(f"{'='*60}\n")
        
        # Sauvegardes
        print("💾 Sauvegarde des résultats...")
        self.save_study(study)
        self.save_study_info(study)
        self.save_best_params(study)
        self.save_trials_dataframe(study)
        # plots generation removed: use the notebook /users/Etu1/21417011/DL_scripts/notebooks/visualize_optuna.ipynb
        
        print(f"\n✅ Tous les résultats sont dans: {self.run_dir}")
        print(f"\n📖 Pour charger la study plus tard:")
        print(f"   import joblib")
        print(f"   study = joblib.load('{self.study_path}')")
        
        return study


def main():
    """Point d'entrée principal"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimisation Optuna pour Go NN")
    
    # Optuna args (removed --study-name)
    parser.add_argument('--trials', type=int, default=50,
                        help='Nombre de trials')
    parser.add_argument('--optimize-epochs', type=int, default=20,
                        help='Nombre d\'epochs par trial')
    
    # Model arg (conservé mais optionnel)
    parser.add_argument('--model', type=str,
                        choices=['MobileGoNetV2', 'ECAGoNet', 'HybridGoNet', 
                                'GoResNet', 'SEGoNet', 'GhostGoNet'],
                        help='Architecture du modèle (optionnel)')
    
    # Hardware (conservé) - make GPU optional so we don't override config by default
    parser.add_argument('--gpu', type=int, default=None,
                        help='ID du GPU à utiliser (optionnel, si non fourni utilise gpu_id depuis la config)')
    
    # Config file (optional) - prefer YAML/JSON config like train.py
    parser.add_argument('--config', type=str, default=None,
                        help='Chemin vers un fichier de config (YAML/JSON). Si absent, utilise configs/training.yaml si présent.')

    # Logging (conservé)
    parser.add_argument('--log-dir', type=str, default='optuna_logs',
                        help='Répertoire des logs')
    
    # Optional Optuna config YAML (if omitted, defaults in OptunaConfig are used)
    parser.add_argument('--optuna-config', type=str, default="configs/optuna.yaml",
                        help='Chemin vers configs/optuna.yaml (optionnel) pour régler lr_min/lr_max, etc.)')
    
    args = parser.parse_args()
    
    # Configurer le GPU
    # Charger la config d'entraînement (priorité: --config > configs/training.yaml > defaults)
    default_yaml = Path("configs/training.yaml")
    if args.config:
        if args.config.endswith(('.yml', '.yaml')):
            try:
                base_config = TrainingConfig.from_yaml(args.config)
                print(f"📄 Configuration YAML chargée depuis: {args.config}")
            except Exception as e:
                print(f"⚠️ Erreur chargement YAML ({args.config}): {e}. Essai JSON.")
                base_config = TrainingConfig.from_json(args.config)
                print(f"📄 Configuration JSON chargée depuis: {args.config}")
        else:
            base_config = TrainingConfig.from_json(args.config)
            print(f"📄 Configuration chargée depuis: {args.config}")
    elif default_yaml.exists():
        try:
            base_config = TrainingConfig.from_yaml(str(default_yaml))
            print(f"📄 Configuration YAML chargée depuis: {default_yaml}")
        except Exception as e:
            print(f"⚠️ Erreur chargement YAML par défaut ({default_yaml}): {e}. Utilisation des valeurs par défaut.")
            base_config = TrainingConfig()
    else:
        base_config = TrainingConfig()
        print("⚙️ Utilisation de la configuration par défaut")
    
    # Override model name if provided via CLI
    if args.model:
        base_config.model_name = args.model
    
    # Override GPU id only if provided explicitly via CLI
    if args.gpu is not None:
        base_config.gpu_id = int(args.gpu)
    
    # Configure device for immediate printing / checks
    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(base_config.gpu_id)
            print(f"🎮 Utilisation du GPU {base_config.gpu_id}: {torch.cuda.get_device_name(base_config.gpu_id)}")
        except Exception as e:
            print(f"⚠️ Impossible de sélectionner GPU {base_config.gpu_id}: {e}")
    else:
        print("⚠️ Aucun GPU détecté, utilisation du CPU")
    
    # Créer la configuration Optuna (préférer YAML CLI > default configs/optuna.yaml > defaults du dataclass)
    optuna_yaml_path = None
    if args.optuna_config:
        optuna_yaml_path = Path(args.optuna_config)
    else:
        cand = Path("configs/optuna.yaml")
        if cand.exists():
            optuna_yaml_path = cand

    if optuna_yaml_path is not None and optuna_yaml_path.exists():
        try:
            optuna_config = OptunaConfig.from_yaml(str(optuna_yaml_path))
            print(f"📄 OptunaConfig chargée depuis: {optuna_yaml_path}")
        except Exception as e:
            print(f"⚠️ Erreur chargement OptunaConfig ({optuna_yaml_path}): {e}. Utilisation des valeurs par défaut.")
            optuna_config = OptunaConfig(n_trials=args.trials, optimize_epochs=args.optimize_epochs, optuna_log_dir=args.log_dir)
    else:
        optuna_config = OptunaConfig(n_trials=args.trials, optimize_epochs=args.optimize_epochs, optuna_log_dir=args.log_dir)
    
    # Coerce numeric fields to the expected types (robust against YAML strings)
    def _safe_float(obj, attr, default):
        try:
            val = getattr(obj, attr, default)
            return float(val) if val is not None else default
        except Exception:
            return default

    def _safe_int(obj, attr, default):
        try:
            val = getattr(obj, attr, default)
            return int(val) if val is not None else default
        except Exception:
            return default

    optuna_config.lr_min = _safe_float(optuna_config, 'lr_min', optuna_config.lr_min)
    optuna_config.lr_max = _safe_float(optuna_config, 'lr_max', optuna_config.lr_max)
    optuna_config.weight_decay_min = _safe_float(optuna_config, 'weight_decay_min', optuna_config.weight_decay_min)
    optuna_config.weight_decay_max = _safe_float(optuna_config, 'weight_decay_max', optuna_config.weight_decay_max)
    optuna_config.eta_min_min = _safe_float(optuna_config, 'eta_min_min', optuna_config.eta_min_min)
    optuna_config.eta_min_max = _safe_float(optuna_config, 'eta_min_max', optuna_config.eta_min_max)
    optuna_config.n_trials = _safe_int(optuna_config, 'n_trials', optuna_config.n_trials)
    optuna_config.optimize_epochs = _safe_int(optuna_config, 'optimize_epochs', optuna_config.optimize_epochs)
    optuna_config.val_check = _safe_int(optuna_config, 'val_check', getattr(optuna_config, 'val_check', 1))
    
    # Afficher les configs
    base_config.print_config()
    optuna_config.print_config()
    
    # Mapper le nom du modèle à la classe
    model_map = {
        'MobileGoNetV2': MobileGoNetV2,
        'ECAGoNet': ECAGoNet,
        'HybridGoNet': HybridGoNet,
        'GoResNet': GoResNet,
        'SEGoNet': SEGoNet,
        'GhostGoNet': GhostGoNet,
    }
    
    # Resolve model class from the chosen model name and fail early with a clear message
    model_class = get_model_class(base_config.model_name)
    if model_class is None:
        raise ValueError(f"Model inconnu: {base_config.model_name}. Vérifiez MODEL_REGISTRY dans models.py")

    # Créer et lancer l'optimiseur
    optimizer = OptunaOptimizer(
        base_config=base_config,
        optuna_config=optuna_config,
        model_class=model_class
    )
    
    study = optimizer.run()
    
    return study


if __name__ == "__main__":
    # Supprimer les warnings
    warnings.filterwarnings("ignore")
    
    # Seed pour reproductibilité
    pl.seed_everything(42, workers=True)
    
    # Lancer l'optimisation
    study = main()