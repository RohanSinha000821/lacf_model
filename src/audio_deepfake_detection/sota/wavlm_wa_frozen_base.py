"""Pinned frozen WavLM Base with the trainable 13-layer WA linear backend."""

import torch

from audio_deepfake_detection.sota.wavlm_wa import WavLMWA
from audio_deepfake_detection.sota.wavlm_wa_last import PRETRAINED_PATH, PRETRAINED_REVISION


class FrozenWavLMBaseWA(WavLMWA):
    def __init__(self):
        if not (PRETRAINED_PATH / 'pytorch_model.bin').is_file():
            raise FileNotFoundError('Pinned local WavLM Base weights required; no download')
        super().__init__(model_name=str(PRETRAINED_PATH))
        self.wavlm.requires_grad_(False)
        self.wavlm.feature_extractor._requires_grad = False
        self.wavlm.eval()
        if sum(p.numel() for p in self.parameters() if p.requires_grad) != 1551:
            raise ValueError('Only 13 layer weights and the 768-to-2 classifier may train')

    def train(self, mode=True):
        super().train(mode)
        self.wavlm.eval()
        return self

    @torch.no_grad()
    def pooled_layers(self, waveforms, attention_mask):
        captured = {}

        def frontend(module, args, output):
            captured['frontend'] = output[0]

        handle = self.wavlm.feature_projection.register_forward_hook(frontend)
        try:
            output = self.wavlm(input_values=waveforms, attention_mask=attention_mask.long(),
                                output_hidden_states=True, return_dict=True)
        finally:
            handle.remove()
        representations = (captured['frontend'], *output.hidden_states[1:])
        if len(representations) != 13:
            raise ValueError('Projected frontend plus twelve Transformer outputs required')
        frame_mask = self.wavlm._get_feature_vector_attention_mask(
            representations[0].shape[1], attention_mask,
        )
        with torch.autocast(waveforms.device.type, enabled=False):
            mask = frame_mask.unsqueeze(-1).float()
            denominator = mask.sum(1).clamp_min(1)
            return torch.stack([(value.float() * mask).sum(1) / denominator
                                for value in representations], dim=1)

    def forward_features(self, features):
        if features.ndim != 3 or features.shape[1:] != (13, self.classifier.in_features):
            raise ValueError('Expected thirteen raw mask-pooled Base representations')
        with torch.autocast(features.device.type, enabled=False):
            weights = self.layer_weights.float().softmax(0)
            pooled = (features.float() * weights[None, :, None]).sum(1)
        return self.classifier(pooled)

    def forward(self, waveforms, attention_mask):
        return self.forward_features(self.pooled_layers(waveforms, attention_mask))

    def backend_state(self):
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items()
                if name == 'layer_weights' or name.startswith('classifier.')}

    def load_backend(self, state):
        expected = {'layer_weights', 'classifier.weight', 'classifier.bias'}
        if set(state) != expected:
            raise ValueError('Sparse backend checkpoint has unexpected keys')
        with torch.no_grad():
            for name, value in state.items():
                target = dict(self.named_parameters())[name]
                if target.shape != value.shape:
                    raise ValueError('Sparse backend checkpoint shape changed')
                target.copy_(value)

    def configuration(self):
        return {
            'model': 'Frozen WavLM-WA Base', 'pretrained': 'microsoft/wavlm-base',
            'pretrained_revision': PRETRAINED_REVISION,
            'trainable_parameters': 1551, 'encoder_trainable': False,
            'encoder_mode': 'eval; no encoder gradients, dropout or layerdrop',
            'classifier': [768, 2], 'layer_mix': '13 global softmax weights; uniform initialization',
            'pooling': 'FP32 validity-mask mean for each layer, then FP32 weighted layer sum',
            'score': 'BF16 spoof logit minus bona-fide logit',
            'disclosure': ('Same waveform policy as original fully fine-tuned Base. '
                           'Pooling precedes mixing to cache full source-dev features; '
                           'mathematically equivalent, not claimed bit-exact to original frame-first reduction.'),
        }
