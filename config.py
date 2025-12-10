"""
Configuration centralisée pour l'entraînement et l'optimisation
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
from typing import Optional

# Add optional YAML support
try:
    import yaml
except Exception:
    yaml = None


# Module-level constants (global, fixed for all runs)
PLANES = 31
MOVES = 361
BOARD_SIZE = 19


@dataclass
class TrainingConfig:
    """Configuration pour l'entraînement"""
    
    # Données (removed per-run planes/moves/board_size — use module constants above)
    # N only
    N: int = 10000  # Nombre d'exemples par epoch
    
    # Architecture
    model_name: str = "GoResNet"
    filters: int = 48
    conv_blocks: int = 8
    expansion_factor: int = 2  # Pour MobileNet
    
    # Entraînement
    epochs: int = 1000
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 3.187836261026488e-06
    momentum: float = 0.9
    # Optimizer choice: 'adamw', 'sgd', 'rmsprop'
    optimizer: str = "adamw"
    # optimizer-specific defaults
    beta1: float = 0.9      # for AdamW
    beta2: float = 0.999    # for AdamW
    alpha: float = 0.99     # for RMSprop (smoothing constant)
    # Loss weighting (both in (0,1))
    weight_policy: float = 0.5
    weight_value: float = 0.5
    # Warmup for scheduler (fraction of total epochs and explicit number of warmup epochs)
    warmup_ratio: float = 0.0
    warmup_steps: int = 0
    
    # Scheduler
    scheduler_T_max: Optional[int] = None  # Si None, utilise epochs
    # If None, use the PyTorch scheduler default (CosineAnnealingLR default eta_min=0.0)
    scheduler_eta_min: Optional[float] = None
    
    # Validation
    val_check: int = 1  # Validation tous les N epochs
    
    # Logging
    log_dir: str = "logs"
    experiment_name: str = "go_training"
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_top_k: int = 3
    
    # Hardware
    gpu_id: int = 0

    # Optuna integration (optional)
    load_optuna_dir: Optional[str] = None  # chemin vers run Optuna pour charger BEST_PARAMS (optionnel)
    
    def __post_init__(self):
        """Initialisation après création"""
        if self.scheduler_T_max is None:
            self.scheduler_T_max = self.epochs
    
    @classmethod
    def from_dict(cls, config_dict):
        """Créer une config depuis un dictionnaire"""
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__annotations__})
    
    @classmethod
    def from_json(cls, json_path):
        """Charger une config depuis un fichier JSON"""
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_yaml(cls, yaml_path):
        """Charger une config depuis un fichier YAML (si PyYAML installé)"""
        if yaml is None:
            raise RuntimeError("PyYAML requis pour charger les fichiers YAML (pip install pyyaml)")
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f) or {}
        return cls.from_dict(config_dict)
    
    def to_dict(self):
        """Convertir en dictionnaire"""
        return asdict(self)
    
    def to_json(self, json_path):
        """Sauvegarder en JSON"""
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"💾 Configuration sauvegardée: {json_path}")
    
    def to_yaml(self, yaml_path):
        """Sauvegarder la config en YAML (si PyYAML installé)"""
        if yaml is None:
            raise RuntimeError("PyYAML requis pour sauvegarder les fichiers YAML (pip install pyyaml)")
        Path(yaml_path).parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        print(f"💾 Configuration (YAML) sauvegardée: {yaml_path}")
    
    def update(self, **kwargs):
        """Mettre à jour les paramètres"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"⚠️ Paramètre inconnu ignoré: {key}")
    
    def get_run_name(self):
        """Générer un nom unique pour le run (conserve experiment_name)"""
        return f"{self.experiment_name}_{self.model_name}_lr{self.learning_rate:.2e}_bs{self.batch_size}_f{self.filters}_blocks{self.conv_blocks}"

    def get_arch_run_name(self):
        """Nom de run basé uniquement sur l'architecture + hyperparamètres (pour structure logs/{arch}/{run})"""
        # include dataset size N for disambiguation
        return f"{self.model_name}_N{int(self.N)}_lr{self.learning_rate:.2e}_bs{self.batch_size}_f{self.filters}_blocks{self.conv_blocks}"
    
    def get_arch_short_name(self):
        """Nom court pour logs (architecture + filtres + blocks + lr + bs)
        Ex: GoResNet_f48_b8_lr1.00e-03_bs256
        """
        # include dataset size N to make the short name unique per-dataset
        return f"{self.model_name}_N{int(self.N)}_f{int(self.filters)}_b{int(self.conv_blocks)}_lr{self.learning_rate:.2e}_bs{self.batch_size}"

    def print_config(self):
        """Afficher la configuration"""
        print("\n" + "="*70)
        print("⚙️  CONFIGURATION")
        print("="*70)
        for key, value in self.to_dict().items():
            print(f"  {key:25s}: {value}")
        print("="*70 + "\n")


@dataclass
class OptunaConfig:
    """Configuration spécifique pour l'optimisation Optuna"""
    
    # Optuna
    n_trials: int = 50
    optimize_epochs: int = 20  # Epochs par trial (plus court pour tester rapidement)
    
    # Recherche d'hyperparamètres
    lr_min: float = 1e-7
    lr_max: float = 9e-1
    weight_decay_min: float = 1e-6
    weight_decay_max: float = 1e-2
    eta_min_min: float = 1e-8
    eta_min_max: float = 1e-5

    # Validation frequency during Optuna trials: number of epochs between validations
    val_check: int = 1
    
    # (No per-run architecture search flags here — architecture kept in TrainingConfig)
    # Batch sizes available if you manually add batch tuning elsewhere
    batch_sizes: tuple = (128, 256, 512)
    
    # Logging Optuna
    optuna_log_dir: str = "optuna_logs"
    
    def to_dict(self):
        """Convertir en dictionnaire"""
        return asdict(self)

    @classmethod
    def from_yaml(cls, yaml_path):
        """Charger une OptunaConfig depuis YAML"""
        if yaml is None:
            raise RuntimeError("PyYAML requis pour charger les fichiers YAML (pip install pyyaml)")
        with open(yaml_path, 'r') as f:
            cfg = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in cfg.items() if k in cls.__annotations__})
    
    def to_yaml(self, yaml_path):
        """Sauvegarder la OptunaConfig en YAML"""
        if yaml is None:
            raise RuntimeError("PyYAML requis pour sauvegarder les fichiers YAML (pip install pyyaml)")
        Path(yaml_path).parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        print(f"💾 OptunaConfig (YAML) sauvegardée: {yaml_path}")
    
    def print_config(self):
        """Afficher la configuration Optuna"""
        print("\n" + "="*70)
        print("🔍 CONFIGURATION OPTUNA")
        print("="*70)
        for key, value in self.to_dict().items():
            print(f"  {key:25s}: {value}")
        print("="*70 + "\n")


def load_best_params_from_optuna(study_dir: str, base_config: TrainingConfig) -> TrainingConfig:
    """
    Charge les meilleurs paramètres depuis un run Optuna et met à jour la config
    
    Args:
        study_dir: Chemin vers le répertoire contenant best_params.py OU chemin direct vers best_params.py
        base_config: Configuration de base à mettre à jour
        
    Returns:
        Configuration mise à jour avec les meilleurs paramètres
    """
    study_path = Path(study_dir)

    # Accept either the file directly or the directory containing best_params.py
    best_params_path = None
    if study_path.is_file():
        if study_path.suffix == '.py':
            best_params_path = study_path
    else:
        candidate = study_path / "best_params.py"
        if candidate.exists():
            best_params_path = candidate
        else:
            # try glob for similar filenames
            for f in study_path.glob("best_params*.py"):
                best_params_path = f
                break

    best_params = None
    if best_params_path is not None and best_params_path.exists():
        # Charger les meilleurs paramètres depuis le fichier Python
        import importlib.util
        spec = importlib.util.spec_from_file_location("best_params", best_params_path)
        best_params_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(best_params_module)
        best_params = getattr(best_params_module, "BEST_PARAMS", None)
        print(f"ℹ️ Chargement best_params depuis: {best_params_path}")
    else:
        # Fallback : essayer de charger study.pkl et extraire best_trial.params
        study_pkl = study_path / "study.pkl"
        if study_pkl.exists():
            try:
                import joblib
                study_obj = joblib.load(study_pkl)
                best_params = study_obj.best_trial.params
                print(f"ℹ️ Chargement best params depuis study.pkl: {study_pkl}")
            except Exception as e:
                raise FileNotFoundError(f"Impossible de charger study.pkl: {e}")
        else:
            raise FileNotFoundError(f"Aucun best_params.py ni study.pkl trouvé dans: {study_dir}")

    if not isinstance(best_params, dict):
        raise ValueError(f"BEST_PARAMS introuvable ou invalide dans {study_dir}")

    # Debug print
    print(f"🔎 Paramètres trouvés par Optuna: {best_params}")

    # Mapper les noms Optuna vers les noms de config
    param_mapping = {
        'learning_rate': 'learning_rate',
        'weight_decay': 'weight_decay',
        'batch_size': 'batch_size',
        'filters': 'filters',
        'conv_blocks': 'conv_blocks',
        'optimizer': 'optimizer',
        'momentum': 'momentum',
        'beta1': 'beta1',
        'beta2': 'beta2',
        'alpha': 'alpha',
        'warmup_ratio': 'warmup_ratio',
        'warmup_steps': 'warmup_steps',
        'weight_policy': 'weight_policy',
        'weight_value': 'weight_value',
    }
    
    # Mettre à jour la config
    updated_params = {}
    for optuna_key, config_key in param_mapping.items():
        if optuna_key in best_params:
            # Convert numpy types to python native if needed
            val = best_params[optuna_key]
            try:
                # for numpy types
                import numpy as _np
                if isinstance(val, (_np.generic,)):
                    val = val.item()
            except Exception:
                pass
            updated_params[config_key] = val
    
    base_config.update(**updated_params)
    
    print(f"✅ Meilleurs paramètres chargés depuis: {study_dir}")
    print(f"📊 Paramètres appliqués: {updated_params}")
    
    return base_config


if __name__ == "__main__":
    # Test de la configuration
    print("Test de la configuration centralisée\n")
    
    # Créer une config
    config = TrainingConfig(
        model_name="ECAGoNet",
        epochs=100,
        learning_rate=0.001
    )
    config.print_config()
    
    # Sauvegarder en JSON
    config.to_json("test_config.json")
    
    # Charger depuis JSON
    loaded_config = TrainingConfig.from_json("test_config.json")
    print("✅ Configuration chargée depuis JSON")
    
    # Optuna config (test)
    optuna_config = OptunaConfig(n_trials=30)
    optuna_config.print_config()