import matplotlib.pyplot as plt
import numpy as np
import supervision as sv
import torch
from groundingdino.util.inference import Model
from mobile_sam import SamPredictor, sam_model_registry
from PIL import Image

GDINO_CHECKPOINT_PATH = "./tools_generate_map/tools/GroundingDINO/groundingdino_swint_ogc.pth"
GDINO_CONFIG_PATH = (
    "./tools_generate_map/tools/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
)
MOBILE_SAM_CHECKPOINT_PATH = "./tools_generate_map/tools/MobileSAM/weights/mobile_sam.pt"


import numpy as np


class SemanticSegmentationPipeline:

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self._grounding_dino_model = Model(
            GDINO_CONFIG_PATH, GDINO_CHECKPOINT_PATH, device=self.device
        )
        self._sam_predictor = SamPredictor(
            sam_model_registry["vit_t"](checkpoint=MOBILE_SAM_CHECKPOINT_PATH)
            .to(device=self.device)
            .eval()
        )

    def _gdino_predict_bboxes(self, image, captions, box_threshold, text_threshold):
        detections, phrases = self._grounding_dino_model.predict_with_caption(
            image, ".".join(captions), box_threshold, text_threshold
        )
        return detections, phrases

    @torch.no_grad()
    def _sam_segment(
        self, image: np.ndarray, detections: sv.Detections
    ) -> np.ndarray:
        if len(detections.xyxy) == 0:
            return np.zeros((0, *image.shape[:2]), dtype=bool)

        self._sam_predictor.set_image(image)

        boxes_xyxy = torch.as_tensor(
            detections.xyxy, device=self.device, dtype=torch.float32
        )

        transformed = self._sam_predictor.transform.apply_boxes_torch(
            boxes_xyxy, image.shape[:2]
        )  # (N,4)

        masks, _, _ = self._sam_predictor.predict_torch(
            boxes=transformed,
            point_coords=None,
            point_labels=None,
            multimask_output=False,
            return_logits=False,
        )
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        masks = masks.bool().detach().cpu().numpy()
        return masks  # (N,H,W)

    def generate_semantic_map(
        self, image, captions, box_threshold=0.3, text_threshold=0.25
    ):
        detections, phrases = self._gdino_predict_bboxes(
            image, captions, box_threshold, text_threshold
        )

        captions_map = {
            caption.lower().replace(" ", ""): caption for caption in captions
        }
        mapped_phrases = {}
        for ph in phrases:
            p = ph.lower().replace(" ", "")
            if p in captions_map:
                mapped_phrases[ph] = captions_map[p]
            else:
                for k in captions_map:
                    if p in k:
                        mapped_phrases[ph] = captions_map[k]
                        break

        if len(detections.xyxy) == 0:
            empty_map = np.zeros(image.shape[:2], dtype=np.uint8)
            return [empty_map], []

        masks = self._sam_segment(image, detections)  # (N,H,W)

        map_list, name_list = [], []
        H, W = masks.shape[1:]
        for i in range(masks.shape[0]):
            ph = phrases[i]
            if ph not in mapped_phrases:
                continue
            class_name = mapped_phrases[ph]
            class_idx = captions.index(
                class_name
            ) 

            semantic_map = np.zeros((H, W), dtype=np.uint8)
            semantic_map[masks[i]] = class_idx + 1
            map_list.append(semantic_map)
            name_list.append(class_name)

        return map_list, name_list
