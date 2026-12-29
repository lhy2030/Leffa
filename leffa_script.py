import functools
import os

import numpy as np
import torch
from PIL import Image

from preprocess.humanparsing.run_parsing import Parsing
from preprocess.openpose.run_openpose import OpenPose
from leffa.transform import LeffaTransform
from leffa.model import LeffaModel
from leffa.inference import LeffaInference
from leffa_utils.densepose_predictor import DensePosePredictor
from leffa_utils.utils import resize_and_center, get_agnostic_mask_hd, get_agnostic_mask_dc


class LeffaVirtualTryOn:
    """Original Leffa virtual try-on (same steps as app.py, without the Gradio UI)."""

    CHECKPOINTS = {
        "viton_hd": "virtual_tryon.pth",
        "dress_code": "virtual_tryon_dc.pth",
    }

    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir

        self.densepose_predictor = DensePosePredictor(
            config_path=f"{ckpt_dir}/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
            weights_path=f"{ckpt_dir}/densepose/model_final_162be9.pkl",
        )
        self.parsing = Parsing(
            atr_path=f"{ckpt_dir}/humanparsing/parsing_atr.onnx",
            lip_path=f"{ckpt_dir}/humanparsing/parsing_lip.onnx",
        )
        self.openpose = OpenPose(
            body_model_path=f"{ckpt_dir}/openpose/body_pose_model.pth",
        )

        # Lazy-loaded try-on models
        self._vt_inference = {}

    def _get_vt_inference(self, model_type: str):
        if model_type not in self._vt_inference:
            # Read the 7 GB checkpoint with mmap so it is not copied into RAM twice
            torch_load = torch.load
            torch.load = functools.partial(torch_load, mmap=True)
            try:
                model = LeffaModel(
                    pretrained_model_name_or_path=f"{self.ckpt_dir}/stable-diffusion-inpainting",
                    pretrained_model=f"{self.ckpt_dir}/{self.CHECKPOINTS[model_type]}",
                    dtype="float16",
                )
            finally:
                torch.load = torch_load
            self._vt_inference[model_type] = LeffaInference(model=model)
        return self._vt_inference[model_type]

    def leffa_predict(
        self,
        src_image_path,
        ref_image_path,
        ref_acceleration=False,
        output_path: str = None,
        step=30,
        scale=2.5,
        seed=42,
        vt_model_type="viton_hd",
        vt_garment_type="upper_body",
        vt_repaint=False,
    ):
        assert vt_model_type in self.CHECKPOINTS, f"Invalid model type: {vt_model_type}"

        src_image = resize_and_center(Image.open(src_image_path).convert("RGB"), 768, 1024)
        ref_image = resize_and_center(Image.open(ref_image_path).convert("RGB"), 768, 1024)
        src_np = np.array(src_image)

        # Mask of the region to be replaced
        model_parse, _ = self.parsing(src_image.resize((384, 512)))
        keypoints = self.openpose(src_image.resize((384, 512)))
        if vt_model_type == "viton_hd":
            mask = get_agnostic_mask_hd(model_parse, keypoints, vt_garment_type)
            seg = self.densepose_predictor.predict_seg(src_np)[:, :, ::-1]
        else:
            mask = get_agnostic_mask_dc(model_parse, keypoints, vt_garment_type)
            iuv = self.densepose_predictor.predict_iuv(src_np)
            seg = np.concatenate([iuv[:, :, :1]] * 3, axis=-1)
        mask = mask.resize((768, 1024))
        densepose = Image.fromarray(seg)

        data = LeffaTransform()({
            "src_image": [src_image],
            "ref_image": [ref_image],
            "mask": [mask],
            "densepose": [densepose],
        })
        inference = self._get_vt_inference(vt_model_type)

        # The pipeline draws its initial noise from the global RNG and ignores `seed`,
        # so seed it here to make results repeatable.
        torch.manual_seed(seed)
        result = inference(
            data,
            ref_acceleration=ref_acceleration,
            num_inference_steps=step,
            guidance_scale=scale,
            seed=seed,
            repaint=vt_repaint,
        )
        gen_image = result["generated_image"][0]

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            gen_image.save(output_path)
            print(f"Result saved at: {output_path}")

        return gen_image, mask, densepose
