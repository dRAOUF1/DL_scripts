"""
Architectures de réseaux de neurones pour le jeu de Go
Tous les modèles héritent de nn.Module et retournent (policy, value)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== Modèle de base (PyTorch) ====================
class GoNetwork(nn.Module):
    """Réseau de neurones pour le jeu de Go avec deux têtes (policy et value)"""

    def __init__(self, planes, filters, moves=361, board_size=19, num_blocks: int = 5):
        super(GoNetwork, self).__init__()

        n_blocks = num_blocks

        self.board_size = board_size

        # Couche convolutionnelle initiale
        self.conv_initial = nn.Conv2d(planes, filters, kernel_size=1, padding=0)

        # Blocs convolutionnels
        self.conv_blocks = nn.ModuleList([
            nn.Conv2d(filters, filters, kernel_size=3, padding=1)
            for _ in range(n_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)

        # Value head
        self.value_conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)
        self.value_fc1 = nn.Linear(board_size * board_size, 50)
        self.value_fc2 = nn.Linear(50, 1)

        # Activations
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self):
        """Initialisation des poids similaire à Keras"""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Backbone
        x = self.relu(self.conv_initial(x))

        for conv_block in self.conv_blocks:
            x = self.relu(conv_block(x))

        # Policy head
        policy = self.relu(self.policy_conv(x))
        policy = policy.flatten(start_dim=1)
        policy = self.softmax(policy)

        # Value head
        value = self.relu(self.value_conv(x))
        value = value.flatten(start_dim=1)
        value = self.relu(self.value_fc1(value))
        # return raw logits for BCEWithLogitsLoss (no sigmoid here)
        value = self.value_fc2(value)

        return policy, value


# ==================== Compact ResNet ====================
class SmallResidualBlock(nn.Module):
    def __init__(self, filters):
        super().__init__()
        mid = max(filters // 2, 8)
        self.conv1 = nn.Conv2d(filters, mid, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, filters, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class CompactPolicyHead(nn.Module):
    def __init__(self, filters, board_size=19, mid_dim=64):
        super().__init__()
        flat = board_size * board_size
        self.conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)
        self.fc1 = nn.Linear(flat, mid_dim)
        self.fc2 = nn.Linear(mid_dim, flat)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=1)


class CompactValueHead(nn.Module):
    def __init__(self, filters, board_size=19, hidden=64):
        super().__init__()
        flat = board_size * board_size
        self.conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)
        self.fc1 = nn.Linear(flat, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        # return raw logits
        return self.fc2(x)


class MiniResGoNetCompact(nn.Module):
    def __init__(self, planes=17, filters=24, num_blocks=3, board_size=19, hidden_value=64):
        super().__init__()
        self.conv_initial = nn.Conv2d(planes, filters, kernel_size=3, padding=1, bias=False)
        self.bn_initial = nn.BatchNorm2d(filters)
        self.relu = nn.ReLU(inplace=True)
        self.blocks = nn.Sequential(*[SmallResidualBlock(filters) for _ in range(num_blocks)])
        self.policy = CompactPolicyHead(filters, board_size, mid_dim=64)
        self.value = CompactValueHead(filters, board_size, hidden=hidden_value)

    def forward(self, x):
        x = self.relu(self.bn_initial(self.conv_initial(x)))
        x = self.blocks(x)
        p = self.policy(x)
        v = self.value(x)
        return p, v


# ==================== ResNet Architecture ====================
class ResidualBlock(nn.Module):
    """Bloc résiduel avec connexion skip"""
    def __init__(self, filters):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class GoResNet(nn.Module):
    """Architecture ResNet optimisée pour <100K paramètres"""
    def __init__(self, planes=17, filters=32, board_size=19, num_blocks: int = 5):
        super().__init__()
        self.board_size = board_size

        n_blocks = num_blocks
        
        # Couche initiale
        self.conv_init = nn.Conv2d(planes, filters, kernel_size=3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(filters)
        
        # Blocs résiduels
        self.res_blocks = nn.ModuleList([
            ResidualBlock(filters) for _ in range(n_blocks)
        ])
        
        # Policy head (SANS fully connected - tout convolutionnel)
        self.policy_conv = nn.Conv2d(filters, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_final = nn.Conv2d(2, 1, kernel_size=1)
        
        # Value head (avec Global Average Pooling)
        self.value_conv = nn.Conv2d(filters, 4, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(4)
        self.value_fc = nn.Linear(4, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Backbone
        x = F.relu(self.bn_init(self.conv_init(x)))
        for block in self.res_blocks:
            x = block(x)
        
        # Policy head (tout convolutionnel)
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = self.policy_final(policy)
        policy = policy.flatten(start_dim=1)
        policy = F.softmax(policy, dim=1)
        
        # Value head (avec GAP pour réduire dimensions)
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = F.adaptive_avg_pool2d(value, 1)
        value = value.flatten(start_dim=1)
        # return raw logits for BCEWithLogitsLoss
        value = self.value_fc(value)
        
        return policy, value


# ==================== MobileNetV2 Architecture ====================
class InvertedResidualBlock(nn.Module):
    """Bloc Inverted Residual (style MobileNetV2)"""
    def __init__(self, in_channels, out_channels, expansion_factor=2):
        super().__init__()
        
        hidden_dim = in_channels * expansion_factor
        
        self.block = nn.Sequential(
            # 1. Expansion (Pointwise 1x1)
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            
            # 2. Depthwise (Depthwise 3x3)
            nn.Conv2d(
                hidden_dim, 
                hidden_dim, 
                kernel_size=3, 
                padding=1, 
                groups=hidden_dim,
                bias=False
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            
            # 3. Projection (Pointwise 1x1) - Linéaire
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return x + self.block(x)

class InvertedResidualBlock2(nn.Module):
    """Bloc Inverted Residual avec option de dilatation pour capturer des motifs plus larges"""
    def __init__(self, in_channels, out_channels, expansion_factor=2, dilation=1):
        super().__init__()
        hidden_dim = in_channels * expansion_factor

        # 1. Expansion (Pointwise 1x1)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)

        # 2. Depthwise (3x3 avec dilatation)
        self.conv2 = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=dilation,  # padding=1 si dilation=1, padding=2 si dilation=2
            groups=hidden_dim,
            bias=False,
            dilation=dilation
        )
        self.bn2 = nn.BatchNorm2d(hidden_dim)

        # 3. Projection (Pointwise 1x1)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        # Connexion résiduelle
        if residual.shape == out.shape:
            out += residual
        return F.relu(out)

class MobileGoNetV2(nn.Module):
    """Architecture style MobileNetV2"""
    def __init__(self, planes, filters, moves, board_size=19, num_blocks=14, expansion_factor=2):
        super(MobileGoNetV2, self).__init__()

        self.board_size = board_size

        # Stem
        self.conv_initial = nn.Conv2d(planes, filters, kernel_size=3, padding=1, bias=False)
        self.bn_initial = nn.BatchNorm2d(filters)
        
        # Body
        self.blocks = nn.ModuleList([
            InvertedResidualBlock(
                in_channels=filters, 
                out_channels=filters, 
                expansion_factor=expansion_factor
            ) 
            for _ in range(num_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)

        # Value head
        self.value_conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)
        self.value_fc1 = nn.Linear(board_size * board_size, 50)
        self.value_fc2 = nn.Linear(50, 1)

        # Activations
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Stem
        x = self.relu(self.bn_initial(self.conv_initial(x)))

        # Body
        for block in self.blocks:
            x = block(x)

        # Policy head
        policy = self.relu(self.policy_conv(x))
        policy = policy.flatten(start_dim=1)
        policy = self.softmax(policy)

        # Value head
        value = self.relu(self.value_conv(x))
        value = value.flatten(start_dim=1)
        value = self.relu(self.value_fc1(value))
        # return logits
        value = self.value_fc2(value)

        return policy, value

class GlobalMobileGoNetV2(nn.Module):
    """Architecture hybride avec :
       - Noyau initial 5x5 pour capturer des motifs globaux
       - Blocs Inverted Residual avec option de dilatation
       - Couche d'attention ECA pour une pondération globale
       - Global Average Pooling (GAP) pour la value
    """
    def __init__(self, planes=31, filters=32, num_blocks=14, board_size=19, use_eca=True):
        super().__init__()
        self.use_eca = use_eca

        # Couche initiale avec noyau 5x5
        self.conv_init = nn.Conv2d(planes, filters, kernel_size=5, padding=2, bias=False)
        self.bn_init = nn.BatchNorm2d(filters)

        # Couche d'attention ECA
        if self.use_eca:
            self.eca = ECALayer(filters)

        # Blocs Inverted Residual avec dilatation progressive
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            # Augmenter la dilatation tous les 4 blocs (ex: 1,1,1,1,2,2,2,2,...)
            dilation = 1 + (i // 4)
            self.blocks.append(InvertedResidualBlock2(filters, filters, dilation=dilation))

        # Têtes légères
        self.policy_conv = nn.Conv2d(filters, 1, kernel_size=1, padding=0, bias=False)
        self.value_conv = nn.Conv2d(filters, filters, kernel_size=1, padding=0, bias=False)
        self.value_fc = nn.Linear(filters, 1)  # Après GAP

    def forward(self, x):
        # Couche initiale + attention globale
        x = F.relu(self.bn_init(self.conv_init(x)))
        if self.use_eca:
            x = self.eca(x)

        # Blocs Inverted Residual avec dilatation
        for block in self.blocks:
            x = block(x)

        # Policy (tout convolutionnel)
        policy = self.policy_conv(x)
        policy = policy.flatten(start_dim=1)
        policy = F.softmax(policy, dim=1)

        # Value (avec Global Average Pooling)
        value = self.value_conv(x)
        value = F.adaptive_avg_pool2d(value, 1).flatten(start_dim=1)
        value = self.value_fc(value)  # Logits pour BCEWithLogitsLoss
        return policy, value
# ==================== ECA Attention ====================
class ECALayer(nn.Module):
    """Efficient Channel Attention - très léger et efficace"""
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float)) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k//2, bias=False)
    
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        return x * y.expand_as(x).sigmoid()


class ECAResidualBlock(nn.Module):
    """Bloc résiduel avec ECA - excellent rapport performance/params"""
    def __init__(self, filters):
        super().__init__()
        mid = max(filters // 2, 16)
        self.conv1 = nn.Conv2d(filters, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, filters, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(filters)
        self.eca = ECALayer(filters)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.eca(out)
        return F.relu(out + residual)


class ECAGoNet(nn.Module):
    """Architecture optimale avec ECA attention (~95K params)"""
    def __init__(self, planes=31, filters=48, num_blocks=8, board_size=19):
        super().__init__()
        # Stem efficace
        self.conv_init = nn.Conv2d(planes, filters, 3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(filters)
        
        # Blocs ECA
        self.blocks = nn.ModuleList([ECAResidualBlock(filters) for _ in range(num_blocks)])
        
        # Policy head ultra-léger
        self.policy_conv1 = nn.Conv2d(filters, 4, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(4)
        self.policy_conv2 = nn.Conv2d(4, 1, 1)
        
        # Value head avec GAP
        self.value_conv = nn.Conv2d(filters, 8, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc = nn.Linear(8, 1)
        
    def forward(self, x):
        x = F.relu(self.bn_init(self.conv_init(x)))
        for block in self.blocks:
            x = block(x)
        
        # Policy
        p = F.relu(self.policy_bn(self.policy_conv1(x)))
        p = self.policy_conv2(p).flatten(1)
        p = F.softmax(p, dim=1)
        
        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = F.adaptive_avg_pool2d(v, 1).flatten(1)
        # return raw logits
        v = self.value_fc(v)
        
        return p, v


# ==================== SE Attention ====================
class SELayer(nn.Module):
    """Squeeze-and-Excitation - classique et efficace"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SEResidualBlock(nn.Module):
    def __init__(self, filters, reduction=8):
        super().__init__()
        mid = max(filters // 2, 16)
        self.conv1 = nn.Conv2d(filters, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, filters, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(filters)
        self.se = SELayer(filters, reduction)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.se(out)
        return F.relu(out + residual)


class SEGoNet(nn.Module):
    """Architecture avec SE attention (~92K params)"""
    def __init__(self, planes=31, filters=48, num_blocks=7, board_size=19):
        super().__init__()
        self.conv_init = nn.Conv2d(planes, filters, 3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(filters)
        self.blocks = nn.ModuleList([SEResidualBlock(filters) for _ in range(num_blocks)])
        
        self.policy_conv1 = nn.Conv2d(filters, 4, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(4)
        self.policy_conv2 = nn.Conv2d(4, 1, 1)
        
        self.value_conv = nn.Conv2d(filters, 8, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc = nn.Linear(8, 1)
        
    def forward(self, x):
        x = F.relu(self.bn_init(self.conv_init(x)))
        for block in self.blocks:
            x = block(x)
        
        p = F.relu(self.policy_bn(self.policy_conv1(x)))
        p = self.policy_conv2(p).flatten(1)
        p = F.softmax(p, dim=1)
        
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = F.adaptive_avg_pool2d(v, 1).flatten(1)
        # return raw logits for BCEWithLogitsLoss
        v = self.value_fc(v)
        
        return p, v


# ==================== GhostNet ====================
class GhostModule(nn.Module):
    """Ghost convolution - génère plus de features avec moins de params"""
    def __init__(self, in_channels, out_channels, kernel_size=1, ratio=2, dw_size=3):
        super().__init__()
        self.out_channels = out_channels
        init_channels = out_channels // ratio
        new_channels = out_channels - init_channels
        
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, 1, kernel_size//2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True)
        )
        
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size//2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        return torch.cat([x1, x2], dim=1)


class GhostBottleneck(nn.Module):
    """Ghost bottleneck block"""
    def __init__(self, in_channels, mid_channels, out_channels):
        super().__init__()
        self.ghost1 = GhostModule(in_channels, mid_channels)
        self.ghost2 = GhostModule(mid_channels, out_channels, kernel_size=1)
        
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
    def forward(self, x):
        residual = x
        x = self.ghost1(x)
        x = self.ghost2(x)
        return F.relu(x + self.shortcut(residual))


class GhostGoNet(nn.Module):
    """Architecture GhostNet - Maximum d'efficacité (~85K params)"""
    def __init__(self, planes=31, filters=64, num_blocks=10, board_size=19):
        super().__init__()
        self.conv_init = nn.Conv2d(planes, filters//2, 3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(filters//2)
        
        self.blocks = nn.ModuleList([
            GhostBottleneck(filters//2 if i == 0 else filters, filters, filters) 
            for i in range(num_blocks)
        ])
        
        self.policy_ghost = GhostModule(filters, 8, kernel_size=1)
        self.policy_conv = nn.Conv2d(8, 1, 1)
        
        self.value_ghost = GhostModule(filters, 16, kernel_size=1)
        self.value_fc = nn.Linear(16, 1)
        
    def forward(self, x):
        x = F.relu(self.bn_init(self.conv_init(x)))
        for block in self.blocks:
            x = block(x)
        
        p = self.policy_ghost(x)
        p = self.policy_conv(p).flatten(1)
        p = F.softmax(p, dim=1)
        
        v = self.value_ghost(x)
        v = F.adaptive_avg_pool2d(v, 1).flatten(1)
        # logits
        v = self.value_fc(v)
        
        return p, v


# ==================== HybridNet ====================
class HybridBlock(nn.Module):
    """Combine ECA + Ghost pour efficacité maximale"""
    def __init__(self, filters):
        super().__init__()
        mid = max(filters // 2, 16)
        
        self.ghost1 = GhostModule(filters, mid, kernel_size=1)
        self.dw_conv = nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False)
        self.bn_dw = nn.BatchNorm2d(mid)
        self.ghost2 = GhostModule(mid, filters, kernel_size=1)
        self.eca = ECALayer(filters)
        
    def forward(self, x):
        residual = x
        out = self.ghost1(x)
        out = F.relu(self.bn_dw(self.dw_conv(out)))
        out = self.ghost2(out)
        out = self.eca(out)
        return F.relu(out + residual)


class HybridGoNet(nn.Module):
    """Architecture hybride optimale (~88K params, meilleures performances)"""
    def __init__(self, planes=31, filters=56, num_blocks=9, board_size=19):
        super().__init__()
        self.conv_init = nn.Conv2d(planes, filters, 3, padding=1, bias=False)
        self.bn_init = nn.BatchNorm2d(filters)
        
        self.blocks = nn.ModuleList([HybridBlock(filters) for _ in range(num_blocks)])
        
        # Heads ultra-légers
        self.policy_conv1 = nn.Conv2d(filters, 4, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(4)
        self.policy_conv2 = nn.Conv2d(4, 1, 1)
        
        self.value_conv = nn.Conv2d(filters, 8, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc = nn.Linear(8, 1)
        
    def forward(self, x):
        x = F.relu(self.bn_init(self.conv_init(x)))
        for block in self.blocks:
            x = block(x)
        
        p = F.relu(self.policy_bn(self.policy_conv1(x)))
        p = self.policy_conv2(p).flatten(1)
        p = F.softmax(p, dim=1)
        
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = F.adaptive_avg_pool2d(v, 1).flatten(1)
        # logits
        v = self.value_fc(v)
        
        return p, v


# ==================== Helper function ====================
def count_parameters(model):
    """Compte le nombre de paramètres entraînables"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==================== Model registry & helpers ====================
# Add your new model class above, then register it here to make it discoverable
# by compute_params.py, train.py and optimize.py.
# Example to add a new model:
# 1) Define class MyNewNet(nn.Module): ...
# 2) Add 'MyNewNet': MyNewNet to MODEL_REGISTRY below
MODEL_REGISTRY = {
    'GoNetwork': GoNetwork,
    'MiniResGoNetCompact': MiniResGoNetCompact,
    'GoResNet': GoResNet,
    'MobileGoNetV2': MobileGoNetV2,
    'ECAGoNet': ECAGoNet,
    'SEGoNet': SEGoNet,
    'GhostGoNet': GhostGoNet,
    'HybridGoNet': HybridGoNet,
    'GlobalMobileGoNetV2': GlobalMobileGoNetV2,
}

def get_model_class(name: str):
    """Retourne la classe de modèle enregistrée pour le nom donné (ou None)."""
    return MODEL_REGISTRY.get(name)


if __name__ == "__main__":
    # Test rapide des modèles (utilise MODEL_REGISTRY pour lister)
    models_to_test = {name: cls for name, cls in MODEL_REGISTRY.items()}
    # instantiate with reasonable default args for the quick test
    models_to_test = {name: cls(planes=31, filters=32, moves=361, num_blocks=5) if name == 'GoNetwork'
                      else (cls(planes=31, filters=24, num_blocks=3) if name == 'MiniResGoNetCompact'
                      else (cls(planes=31, filters=32, moves=361, num_blocks=8) if name == 'MobileGoNetV2'
                      else cls(planes=31, filters=48, num_blocks=8)))
                      for name, cls in models_to_test.items()}
    
    print("=" * 70)
    print("Test des architectures de modèles")
    print("=" * 70)
    
    test_input = torch.randn(2, 31, 19, 19)
    
    for name, model in models_to_test.items():
        try:
            policy, value = model(test_input)
            params = count_parameters(model)
            print(f"{name:20s} | Params: {params:>7,d} | Policy: {tuple(policy.shape)} | Value: {tuple(value.shape)}")
        except Exception as e:
            print(f"{name:20s} | ERROR: {e}")
    
    print("=" * 70)