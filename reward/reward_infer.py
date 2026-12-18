import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import av
import clip
import numpy as np
import ruamel.yaml as yaml
import torch
from mantis.models.idefics2 import Idefics2ForSequenceClassification
from mmaction.utils import register_all_modules
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from transformers import AutoProcessor

from character.BLIP.blip_models.blip_pretrain import blip_pretrain
from character.BLIP.infer_retrieval_pretrain_v2 import (
    compute_gallery_embeds,
    create_gallery,
    create_query,
    evaluation,
)
from character.samurai.samurai_with_gdino_t2v import infer_groundino
from models.blip_pretrain import blip_pretrain as blip_pretrain_img
from models.blip_pretrain_text import blip_pretrain as blip_pretrain_text
from models.load import init_actionclip

os.environ["TOKENIZERS_PARALLELISM"] = "false"

REWARD_DIR = Path(__file__).resolve().parent

REGRESSION_QUERY_PROMPT = """
Suppose you are an expert in judging and evaluating the quality of AI-generated videos,
please watch the following frames of a given video and see the text prompt for generating the video,
then give scores from quality dimensions: the quality of the video in terms of clearness, resolution, brightness, and color

Output a float number from 0 to 100,
the higher the number is, the better the video performs in that sub-score, 
the lowest 0 means Bad, the highest 100 means Perfect/Real (the video is like a real video)

For this video, the text prompt is "{text_prompt}",
all the frames of video are as follows:
"""

DEFAULT_VIDEO_PATH = REWARD_DIR / "asset/video/cartoon_films_da_dou_1.mp4"
DEFAULT_IMAGE_PATH = REWARD_DIR / "asset/image/cartoon_films_da_dou_1.png"
DEFAULT_PROMPT = (
    "In this video, a group of samurai are depicted in a forest at night, engaged in a confrontation. "
    "The samurai are dressed in traditional armor and carry swords, indicating a historical or fantasy setting. "
    "The scene is filled with tension as the characters face each other, their expressions and body language "
    "suggesting a high-stakes encounter. The forest backdrop, illuminated by the light of the samurai's torches, "
    "adds a dramatic and mysterious atmosphere to the scene. The video captures the essence of a classic samurai "
    "story, with elements of honor, betrayal, and the clash of ideologies."
)

ROUND_DIGIT = 3
MAX_NUM_FRAMES = 24
MAX_LENGTH = 144
IMAGE_SIZE = 224


def _read_video_pyav(container, indices) -> np.ndarray:
    indices = np.asarray(indices, dtype=int)
    if indices.size == 0:
        raise ValueError("No frame indices were selected from the video.")
    indices_set = set(indices.tolist())
    frames = []
    container.seek(0)
    start_index = int(indices[0])
    end_index = int(indices[-1])
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= start_index and i in indices_set:
            frames.append(frame)
    if not frames:
        raise ValueError("Failed to decode any frames from the video.")
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])


def sample_video_frames(video_path: str) -> List[Image.Image]:
    with av.open(str(video_path)) as container:
        total_frames = container.streams.video[0].frames
        if total_frames <= 0:
            raise ValueError(f"Video has no frames: {video_path}")
        if total_frames > MAX_NUM_FRAMES:
            indices = np.arange(
                0,
                min(total_frames, MAX_LENGTH),
                min(total_frames, MAX_LENGTH) / MAX_NUM_FRAMES,
            ).astype(int)
        else:
            indices = np.arange(total_frames)
        raw_frames = _read_video_pyav(container, indices)
    return [Image.fromarray(x) for x in raw_frames]


def prepare_text_embedding(device):
    # for 2 types infer:
    PROMPTs = ['The protagonist has a large range of movement, such as running, jumping, dancing, or waving arms.',
               'The protagonist remain stationary in the video with no apparent movement.']

    # for 6 types infer:
    # PROMPTs = [ 'The protagonist has a large range of movement, such as running, jumping, dancing, or waving arms.',
    #             'The video contains multiple distinct shots, with significant changes in scenes or perspectives.',
    #             'Camera movement, the protagonist has small-scale body movements',
    #             'The protagonist performs some facial movements, such as changes in expressions, eye movements, or mouth movements.',
    #             'The protagonist remain stationary in the video with no apparent movement.',
    #             'No person in Video.']
    templates = ['{}']
    text = torch.cat([clip.tokenize(templates[0].format(c)) for c in PROMPTs]).to(device)
    return text


def load_key_image(image_size, img_path, device):
    raw_image = img_path
    if isinstance(img_path, (str, Path)):
        raw_image = Image.open(img_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    ])
    image = transform(raw_image).unsqueeze(0).to(device)
    return image


def _resolve_path(path, base_dir: Path) -> str:
    p = Path(path).expanduser()
    if p.exists() or p.is_absolute():
        return str(p)
    candidate = base_dir / p
    return str(candidate) if candidate.exists() else str(p)


class AnimeRewardEvaluator:
    def __init__(
        self,
        weights_dir: str = "./weights",
        character_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        character_root = Path(_resolve_path(character_dir or "./character", REWARD_DIR))
        weights_root = Path(_resolve_path(weights_dir, REWARD_DIR))

        quality_model_name = str(weights_root / "mantis-8b-idefics2-video-eval-24frame-quality_4096_regression/checkpoint-final")
        smooth_model_name = str(weights_root / "mantis-8b-idefics2-video-eval-24frame-benchmark-1epoch_4096_regression/checkpoint-final")

        self.quality_processor = AutoProcessor.from_pretrained(quality_model_name, torch_dtype=torch.bfloat16)
        self.quality_model = Idefics2ForSequenceClassification.from_pretrained(
            quality_model_name, torch_dtype=torch.bfloat16
        ).eval().to(self.device)

        self.smooth_processor = AutoProcessor.from_pretrained(smooth_model_name, torch_dtype=torch.bfloat16)
        self.smooth_model = Idefics2ForSequenceClassification.from_pretrained(
            smooth_model_name, torch_dtype=torch.bfloat16
        ).eval().to(self.device)

        img_video_con_name = str(weights_root / "Pretrain_humangt_meanvideo_trainset_wGT/checkpoint_06.pth")
        self.img_video_con_model = blip_pretrain_img(
            pretrained=img_video_con_name, image_size=IMAGE_SIZE, vit='base',
            vit_grad_ckpt=False, vit_ckpt_layer=0, queue_size=57600
        ).eval().to(self.device)

        text_video_con_name = str(weights_root / "Pretrain_text_humangt_meanvideo_trainset_wGT_random_samescore/checkpoint_05.pth")
        self.text_video_con_model = blip_pretrain_text(
            pretrained=text_video_con_name, image_size=IMAGE_SIZE, vit='base',
            vit_grad_ckpt=False, vit_ckpt_layer=0, queue_size=57600
        ).eval().to(self.device)

        register_all_modules(True)
        motion_model_name = str(weights_root / "testvl-pre76-top187-rec69.pth")
        self.motion_model, _ = init_actionclip(motion_model_name, device=self.device, mode='self')
        with torch.no_grad():
            motion_text = prepare_text_embedding(self.device)
            self.text_features = self.motion_model.encode_text(motion_text)

        self.config_path = character_root / "BLIP/blip_configs/eval_pretrain.yaml"
        yaml_loader = yaml.YAML(typ='rt')
        with open(self.config_path, 'r') as config_file:
            self.character_config = yaml_loader.load(config_file)

        character_model_name = str(character_root / "IP_checkpoints/blip_checkpoints/animate_recoginzer.pth")
        self.character_model = blip_pretrain(
            pretrained=character_model_name,
            image_size=self.character_config['image_size'],
            vit=self.character_config['vit'],
            vit_grad_ckpt=self.character_config['vit_grad_ckpt'],
            vit_ckpt_layer=self.character_config['vit_ckpt_layer'],
            queue_size=self.character_config['queue_size'],
        ).eval().to(self.device)

        self.frame_nums = 8
        gallery_folder = str(character_root / "videos")
        self.gallery_loader = create_gallery(self.character_config, self.frame_nums, gallery_folder)
        self.gallery_embeds = compute_gallery_embeds(self.character_model, self.gallery_loader, self.device)

    @torch.no_grad()
    def evaluate(
        self,
        video_path: str,
        video_prompt: str,
        img_path: Optional[str] = None,
        character_save_dir: str = "character_save",
    ) -> dict:
        frames = sample_video_frames(video_path)
        eval_prompt = REGRESSION_QUERY_PROMPT.format(text_prompt=video_prompt)
        num_image_token = eval_prompt.count("<image>")
        if num_image_token < len(frames):
            eval_prompt += "<image> " * (len(frames) - num_image_token)

        flatten_images = list(frames)
        img_all = torch.cat(
            [load_key_image(IMAGE_SIZE, x, self.device).unsqueeze(0) for x in flatten_images], dim=1
        )

        motion_indices = torch.linspace(0, len(frames) - 1, steps=8).long()
        video_features = self.motion_model.encode_video(img_all[:, motion_indices, :, :, :])
        video_features = video_features / video_features.norm(dim=-1, keepdim=True)
        text_features = self.text_features / self.text_features.norm(dim=-1, keepdim=True)
        probs = (100.0 * video_features @ text_features.T).softmax(dim=-1)
        motion_score = probs.detach().cpu()[0, 0].item()

        key_image = load_key_image(IMAGE_SIZE, img_path, self.device) if img_path is not None else None
        ivc_sim_out = self.img_video_con_model.inference(img_all, video_prompt, key_image)
        tvc_sim_out = self.text_video_con_model.inference(img_all, video_prompt, key_image)
        ivc_sim = float(np.mean(ivc_sim_out.detach().cpu().numpy()))
        tvc_sim = float(np.mean(tvc_sim_out.detach().cpu().numpy()))

        quality_inputs = self.quality_processor(text=eval_prompt, images=flatten_images, return_tensors="pt")
        quality_inputs = {k: v.to(self.quality_model.device) for k, v in quality_inputs.items()}
        smooth_inputs = self.smooth_processor(text=eval_prompt, images=flatten_images, return_tensors="pt")
        smooth_inputs = {k: v.to(self.smooth_model.device) for k, v in smooth_inputs.items()}

        quality_logits = self.quality_model(**quality_inputs).logits
        smooth_logits = self.smooth_model(**smooth_inputs).logits
        quality_score = round(quality_logits[0, 0].item(), ROUND_DIGIT) / 100
        smooth_score = round(smooth_logits[0, 0].item(), ROUND_DIGIT) / 100

        infer_groundino(video_path, character_save_dir, self.device, image_path=img_path)
        self.character_config['query'] = os.path.join(
            character_save_dir, os.path.splitext(os.path.basename(video_path))[0]
        )
        query_loader = create_query(self.character_config, self.frame_nums)
        ip_score = evaluation(
            self.character_model, self.gallery_loader, self.gallery_embeds,
            query_loader, self.frame_nums, self.device
        )

        return {
            "visual_smooth": smooth_score,
            "visual_motion": motion_score,
            "visual_quality": quality_score,
            "text-video_consist": tvc_sim,
            "img-video_consist": ivc_sim,
            "character_consist": ip_score,
        }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate animation videos with AnimeReward.")
    parser.add_argument("--video_path", type=str, default=str(DEFAULT_VIDEO_PATH),
                        help="Path to a single video file (ignored when --input_jsonl is set).")
    parser.add_argument("--image_path", type=str, default=str(DEFAULT_IMAGE_PATH),
                        help="Path to the reference image for the video.")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Text prompt used to generate the video.")
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="Path to a UTF-8 text file containing the video prompt.")
    parser.add_argument("--input_jsonl", type=str, default=None,
                        help='JSONL manifest for batch evaluation; each line needs "video_path", "prompt", and optional "image_path"/"id".')
    parser.add_argument("--output_path", type=str, default="result",
                        help="Directory to save eval_results.json (single) or eval_results.jsonl (batch).")
    parser.add_argument("--weights_dir", type=str, default="./weights",
                        help="Directory containing the AnimeReward checkpoints.")
    parser.add_argument("--character_dir", type=str, default=None,
                        help="Directory containing character checkpoints and gallery (defaults to ./character).")
    parser.add_argument("--device", type=str, default=None,
                        help="Torch device, e.g. cuda, cuda:0, or cpu (auto-detected by default).")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)
    evaluator = AnimeRewardEvaluator(
        weights_dir=args.weights_dir,
        character_dir=args.character_dir,
        device=args.device,
    )

    if args.input_jsonl:
        output_name = os.path.join(args.output_path, "eval_results.jsonl")
        with open(args.input_jsonl, "r", encoding="utf-8") as fin:
            records = [json.loads(line) for line in fin if line.strip()]
        with open(output_name, "w", encoding="utf-8") as fout:
            for idx, item in enumerate(tqdm(records, desc="Evaluating videos")):
                video_path = item["video_path"]
                prompt = item["prompt"]
                image_path = item.get("image_path")
                scores = evaluator.evaluate(
                    video_path=video_path,
                    video_prompt=prompt,
                    img_path=image_path,
                    character_save_dir=os.path.join(args.output_path, "character_save"),
                )
                record = {"id": item.get("id", idx), "video_path": video_path, **scores}
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
        print(f"Evaluation results saved to {output_name}")
        return

    video_prompt = DEFAULT_PROMPT
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            video_prompt = f.read().strip()
    elif args.prompt is not None:
        video_prompt = args.prompt

    results_dict = evaluator.evaluate(
        video_path=args.video_path,
        video_prompt=video_prompt,
        img_path=args.image_path,
    )
    print(results_dict)
    output_name = os.path.join(args.output_path, "eval_results.json")
    with open(output_name, "w", encoding="utf-8") as json_file:
        json.dump(results_dict, json_file)
    print(f"Evaluation results saved to {output_name}")


if __name__ == "__main__":
    main()
