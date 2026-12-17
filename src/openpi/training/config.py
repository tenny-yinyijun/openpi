"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.bike_rotor_policy as bike_rotor_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotBikeRotorDataConfig(DataConfigFactory):
    """Data config for a TRI/LBM bimanual dual-Panda LeRobot dataset.

    State = 16-d measured joint state; actions = 20-d cartesian xyzrot6g (absolute).
    Build the LeRobot dataset with examples/bike_rotor/convert_bike_rotor_to_lerobot.py.

    Task-agnostic despite the name: every LBM task on this rig shares the 3 stored views, the
    16-d state and the 20-d action, so bike rotor / breakfast table / clean spill differ only
    in ``repo_id`` (which also selects the per-task norm stats) and the per-episode prompt.
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # Remap the LeRobot dataset keys to the keys BikeRotorInputs expects.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.base",
                        "observation/left_wrist_image": "observation.images.left_wrist",
                        "observation/right_wrist_image": "observation.images.right_wrist",
                        "observation/state": "observation.state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # Robot-specific transforms (applied in training AND inference). Actions stay
        # absolute -- no DeltaActions transform (state is joint-space, action is task-space).
        data_transforms = _transforms.Group(
            inputs=[bike_rotor_policy.BikeRotorInputs(model_type=model_config.model_type)],
            outputs=[bike_rotor_policy.BikeRotorOutputs()],
        )

        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # Fraction of episodes held out (episode-level, deterministic) for a validation set.
    # 0 disables validation entirely (original behavior). e.g. 0.05 = 5% of episodes.
    val_fraction: float = 0.0
    # How often (in steps) to evaluate and log validation loss. Only used if val_fraction>0.
    val_interval: int = 1000
    # Number of val batches to average per evaluation.
    num_val_batches: int = 20

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# The base policies the *_dagger configs continue from, as collected by open-world's
# `scripts/dagger.py`. RELATIVE ON PURPOSE: this repo is the `external/openpi` submodule of
# open-world and train.py is always launched from here (that is what `dagger.py finetune`
# prints), so this resolves without hardcoding one machine's home. CheckpointWeightLoader
# passes local paths through `maybe_download`, which raises FileNotFoundError on a miss --
# a wrong cwd fails loudly rather than training from the wrong weights.
_DAGGER_POLICIES = "../../data/dagger/policies/"

# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=15),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
        fsdp_devices=2,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=90_000,
        save_interval=5000,
        keep_period=5000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    
    ################################################################################################
    ###############################             MANISKILL              #############################
    ################################################################################################
    TrainConfig(
        name="pi0_maniskill_t0_test_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/mani-t0-test",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=50_000,
        save_interval=1000,
        keep_period=2000,
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_maniskill_all_jointpos_lora",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/maniskill-all-jointpos",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=100_000,
        save_interval=1000,
        keep_period=5000,
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    ################################################################################################
    TrainConfig(
        name="pi0_maniskill_all_tasks_pd_joint_vel_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/mani-all-task-pd-joint-vel",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=80_000,
        save_interval=1000,
        keep_period=5000,
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_maniskill_all_tasks_pd_joint_pos_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/mani-all-task-pd-joint-pos",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=80_000,
        save_interval=1000,
        keep_period=5000,
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_maniskill_all_tasks_pd_joint_pos_low_mem_finetune_backup",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/mani-all-task-pd-joint-pos",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=80_000,
        save_interval=1000,
        keep_period=5000,
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_maniskill_all_tasks_pd_joint_vel_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/mani-all-task-pd-joint-vel",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=50_000,
        save_interval=1000,
        keep_period=2000,
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            # repo_id="physical-intelligence/libero",
            repo_id="tennyyin/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        fsdp_devices=2,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            # repo_id="physical-intelligence/libero",
            repo_id="tennyyin/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        # num_train_steps=30_000,
        # save_interval=500,
        # keep_period=500,
        num_train_steps=90_000,
        save_interval=5000,
        keep_period=5000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    
    # libero 90
    # TrainConfig(
    #     # Change the name to reflect your model and dataset.
    #     name="pi0_libero90",
    #     # Here you define the model config -- In this example we use pi0 as the model
    #     # architecture and perform *full* finetuning. in the examples below we show how to modify
    #     # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
    #     model=pi0.Pi0Config(),
    #     # Here you define the dataset you are training on. In this example we use the Libero
    #     # dataset. For your own dataset, you can change the repo_id to point to your dataset.
    #     # Also modify the DataConfig to use the new config you made for your dataset above.
    #     data=LeRobotLiberoDataConfig(
    #         repo_id="tennyyin/libero90",
    #         base_config=DataConfig(
    #             # This flag determines whether we load the prompt (i.e. the task instruction) from the
    #             # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
    #             # a field called ``prompt`` in the input dict. The recommended setting is True.
    #             prompt_from_task=True,
    #         ),
    #     ),
    #     # Here you define which pre-trained checkpoint you want to load to initialize the model.
    #     # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
    #     weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
    #     # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
    #     # Check the base TrainConfig class for a full list of available hyperparameters.
    #     save_interval=2000,
    #     keep_period=2000,
    #     num_train_steps=100_000,
    #     fsdp_devices=2,
    # ),
    TrainConfig(
        name="pi0_fast_libero90",
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="tennyyin/libero90",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        save_interval=2000,
        keep_period=2000,
        num_train_steps=100_000,
    ), 
    TrainConfig(
        name="pi0_fast_libero90_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            # repo_id="physical-intelligence/libero",
            repo_id="tennyyin/libero90",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        save_interval=2000,
        keep_period=2000,
        num_train_steps=100_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning TRI/LBM BimanualBikeRotorInstall configs (bimanual dual-Panda).
    # State = 16-d measured joint positions+grippers; actions = 20-d cartesian xyzrot6g.
    # Build the dataset with examples/bike_rotor/convert_bike_rotor_to_lerobot.py, then
    # `uv run scripts/compute_norm_stats.py --config-name pi0_bike_rotor` before training.
    #
    TrainConfig(
        name="pi0_bike_rotor",
        # Full fine-tuning of pi0-base (no freeze_filter, no LoRA variant).
        model=pi0_config.Pi0Config(action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/bike_rotor_cartesian",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        batch_size=32,
        # Hold out 5% of episodes for validation-loss logging (every val_interval steps).
        val_fraction=0.05,
        val_interval=1000,
    ),
    TrainConfig(
        name="pi05_bike_rotor",
        # Full fine-tuning of pi05-base. pi05 uses quantile normalization automatically.
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/bike_rotor_cartesian",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
        # Hold out 5% of episodes for validation-loss logging (every val_interval steps).
        val_fraction=0.05,
        val_interval=1000,
    ),
    # Base policy of the pack-lunch DAgger tasks (final_pack_*), copied verbatim from ~/workspace/openpi, where
    # pre0911 @10000 was trained. state_dropout is 0 there, so serving is identical under this checkout.
    TrainConfig(
        name="pi05_pack_lunch",  # BimanualPackLunch, 200 teleop eps (ruggles)
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/pack_lunch_cartesian",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
        val_fraction=0.05,
        val_interval=1000,
        save_interval=5000,
        keep_period=10_000,
    ),
    #
    # Policy DAgger: continue pi05_bike_rotor_v5 on the corrections collected against it,
    # mixed 50/50 with demonstrations. Both decisions DAGGER_PI05.md S6 flags as
    # non-mechanical are made explicitly here.
    TrainConfig(
        name="pi05_bike_rotor_dagger",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/bike_rotor_dagger_mix50",
            # Pin norm stats to the ORIGINAL asset. asset_id defaults to repo_id, so a new
            # repo_id looks for stats that do not exist -- and computing fresh quantiles
            # from a few thousand correction-heavy frames would move pi0.5's normalization
            # out from under an already-trained action head.
            # assets_dir must be given too: it defaults to the assets dir keyed by THIS
            # config's name (assets/pi05_bike_rotor_dagger/), which does not exist, and
            # _load_norm_stats swallows the FileNotFoundError and returns None -- i.e. it
            # would train UNNORMALIZED with only an info-level log to say so.
            assets=AssetsConfig(assets_dir="assets/pi05_bike_rotor",
                                asset_id="tri/bike_rotor_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        # DAgger CONTINUES the policy the data was collected against -- not pi05_base like
        # every other bike config. Starting from base would discard exactly the behaviour
        # these corrections were recorded to repair.
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_bike_rotor_v5/params"),
        # ~3.6k frames at batch 32 is ~112 steps/epoch. Short run, low LR, short warmup:
        # the 1k-step default warmup would be half the run.
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=2_000,
            decay_lr=1e-6,
        ),
        num_train_steps=2_000,
        batch_size=32,
        save_interval=500,
        val_fraction=0.05,
        val_interval=250,
    ),
    #
    # Two more tasks from the same rig, deliberately identical to pi05_bike_rotor apart from
    # the dataset: same 3 views, same 16-d state, same 20-d action, same schedule. Convert with
    # `--task <LBM task dir>` and compute norm stats per task (they are keyed by repo_id).
    # Note the epoch counts differ a lot at a fixed 30k x 32: bike rotor 519.8k frames ~ 1.8
    # epochs, breakfast table 278.7k ~ 3.4, clean spill 54.2k ~ 17.7. Kept identical for
    # comparability; watch clean spill's val loss for overfitting rather than assuming 30k.
    #
    # A checkpoint here is 42.7 GB (params + EMA + Adam state). The default 1000-step cadence
    # costs ~14 min of stalled training per save on the NFS home (~50 MB/s) and leaves ~300 GB
    # behind, so save 6x less often and keep every 10k step. Not needed on SageMaker, where
    # checkpoints go to S3 -- hence the difference from pi05_bike_rotor.
    TrainConfig(
        name="pi05_breakfast_table",  # BimanualSetUpBreakfastTable, 341 teleop eps (hersey)
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/breakfast_table_cartesian",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
        val_fraction=0.05,
        val_interval=1000,
        save_interval=5000,
        keep_period=10_000,
    ),
    TrainConfig(
        name="pi05_clean_spill",  # BimanualCleanUpSpill, 151 teleop eps (ruggles, same as bike)
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_cartesian",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
        val_fraction=0.05,
        val_interval=1000,
        save_interval=5000,
        keep_period=10_000,
    ),
    #
    # Policy DAgger on clean spill: continue pi05_clean_spill_v2_3999 on the corrections
    # collected against it, mixed 50/50 with demonstrations. Same recipe as
    # pi05_bike_rotor_dagger -- see that config for why each non-mechanical choice is made.
    TrainConfig(
        name="pi05_clean_spill_dagger",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_dagger_mix50",
            # Pin norm stats to the ORIGINAL asset, as on bike: a new repo_id would look for
            # stats that do not exist, and assets_dir defaults to this config's own name
            # (assets/pi05_clean_spill_dagger/), which _load_norm_stats would swallow as a
            # FileNotFoundError and train UNNORMALIZED.
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        # CONTINUE the policy the corrections were collected against, not pi05_base.
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=2_000,
            decay_lr=1e-6,
        ),
        num_train_steps=2_000,
        batch_size=32,
        save_interval=500,
        val_fraction=0.05,
        val_interval=250,
    ),
    #
    # Policy DAgger on clean spill, ROUND 2: the union of r1 (5 legacy anchors) and the
    # 2026-08-31 session on distractor anchors 00-09. Same recipe and same base policy as
    # pi05_clean_spill_dagger -- it is kept as a separate config, rather than edited, so
    # r1's dataset and checkpoints stay reproducible.
    #
    # The step budget IS resized, unlike the copy-paste that pi05_breakfast_table_dagger
    # warns about. r1's mix50 was ~3.6k frames = ~112 steps/epoch, and 2k steps bought it
    # ~18 epochs. mix50_v2 is 9,161 frames (4,428 dagger + 4,733 demo) = ~286 steps/epoch
    # at batch 32, so 2k steps would be only ~7 epochs. 5k keeps the ~18 epochs r1 had.
    # Read the val loss before trusting that number -- it is scaled, not measured.
    TrainConfig(
        name="pi05_clean_spill_dagger_v2",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_dagger_mix50_v2",
            # Pinned to the ORIGINAL asset for the same reason as r1: a new repo_id has no
            # stats of its own, and assets_dir defaulting to this config's name would be
            # swallowed as a FileNotFoundError and train UNNORMALIZED.
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        # CONTINUE the policy every take in both sessions was collected against.
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=5_000,
            decay_lr=1e-6,
        ),
        num_train_steps=5_000,
        batch_size=32,
        # 250, not 1_000: this job has been killed twice by an environmental mmap-exhaustion
        # crash in the video decoder, and at save_interval=1_000 the second crash (step
        # ~1_840) threw away 840 steps because the only checkpoint on disk was 1_000.
        save_interval=250,
        val_fraction=0.05,
        val_interval=250,
    ),
    #
    # The 8-GPU form of pi05_clean_spill_dagger_v2. Same data, same starting weights, same
    # pinned norm stats -- only the parallelism and the things the batch size forces.
    #
    # PARALLELISM: fsdp_devices=2, i.e. a 4x2 mesh. openpi's mesh is
    # (device_count // fsdp_devices, fsdp_devices) over (batch, fsdp), so 8 devices at
    # fsdp_devices=2 is 4-way DATA parallel x 2-way STATE sharding.
    #
    # fsdp_devices=1 (pure 8-way DP) was tried first and OOM'd on every co-tenanted GPU,
    # short by 16.65 GiB. The reason is the point of this comment: pure data parallelism
    # REPLICATES the whole train_state on every device, so going 1 -> 8 GPUs saves no
    # parameter memory at all; it only divides the activations. The train_state here is
    # ~37.5 GB (params + optimizer, per the checkpoint restore log) against ~33 GB of
    # activations at batch 32 -- so the replicated term is the LARGER one, and sharding it
    # is what makes the batch affordable.
    #
    # BATCH 128 on the 4-wide data axis = 32/device, exactly the per-device batch the
    # single-GPU config was measured at (~70.2 GB peak, XLA's own rematerialization
    # warning). Same activations, half the state => ~52 GB/device, which fits the ~65 GB
    # free on a node whose GPUs are not all idle. train.py also requires
    # batch_size % device_count == 0.
    #
    # LR 2e-5 = 1e-5 * sqrt(128/32). SQRT, not linear (which would be 4e-5): this is a short
    # low-LR CONTINUATION of an already-trained policy, so the failure mode of too much LR is
    # damaging what pi0.5 already knows, not slow convergence. Revisit if val plateaus early.
    #
    # 1,500 steps ~= 21 epochs over the 9,161-frame mix at batch 128 (~72 steps/epoch),
    # comparable to the ~18 epochs the 1-GPU config targets. Same caveat: scaled, not
    # measured -- read the val curve.
    TrainConfig(
        name="pi05_clean_spill_dagger_v2_8gpu",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_dagger_mix50_v2",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=2e-5,
            decay_steps=1_500,
            decay_lr=1e-6,
        ),
        num_train_steps=1_500,
        batch_size=128,
        fsdp_devices=2,
        save_interval=250,
        val_fraction=0.05,
        val_interval=100,
    ),
    #
    # Clean-spill DAgger round 3 -- the FIRST round on the hand-picked 25/10 suite, i.e. registry
    # task `final_tri_spill` r1 (session 20260913_214804, 51 takes over all 25 train anchors,
    # 2,591 blocks of which 691 human). A THIRD config rather than an edit of _v2, for the same
    # reason _v2 was not an edit of the original: _v2's dataset and checkpoints stay reproducible.
    #
    # Everything load-bearing is unchanged from _v2_8gpu, deliberately -- same starting weights
    # (pi05_clean_spill_v2_3999, the policy all 51 takes were collected against), same pinned
    # norm stats, and the same PER-DEVICE batch of 32. Only the repo_id, the device count and the
    # step budget move, so a v2-vs-v3 comparison is a comparison of the DATA.
    #
    # SIX devices, not eight, and that is why the batch is 96 rather than 128. The 8-device form
    # was launched first on dgx08 and died at step 0 with `ncclGroupEnd() ... Cuda failure 2 'out
    # of memory'`: one of the eight GPUs had 24 GB of another user's job on it, and
    # XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 preallocates 60 GB on EVERY visible device, which does
    # not fit in that GPU's remaining 56 GB. The fix is to hand the job only empty devices.
    # The mesh is (device_count // fsdp_devices, fsdp_devices) = (3, 2), so batch 96 keeps
    # 96/3 = 32 per device -- the exact per-device batch _v2 was measured at (~52 GB/device with
    # the state sharded). Give it 8 empty GPUs and batch 128 is the better setting; on a
    # co-tenanted node, pick the batch from the number of EMPTY devices, not the number present.
    #
    # LR 1.73e-5 = 1e-5 * sqrt(96/32), the same sqrt rule (not linear) and for the same reason as
    # _v2_8gpu: this is a short low-LR continuation, so the risk of too much LR is damaging what
    # pi0.5 already knows.
    #
    # 4,000 STEPS, re-derived rather than copied: mix50_v3 is 20,529 rows (10,211 correction +
    # 10,318 demo, 50.3% demo) = ~214 steps/epoch at batch 96, so 4,000 is ~18.7 epochs -- the
    # same ~18-21 epochs r1 and r2 were sized to. r2's 1,500 would be only ~7 here.
    # Still SCALED ARITHMETIC, not a measured optimum: r2's val was still descending at its last
    # recorded step while r1's bottomed at 250, so read the val curve and pick a checkpoint by it
    # rather than assuming the last one is best.
    #
    # keep_period=1_000, NOT the default 5_000, and this is the one line that stops that from
    # being impossible: the manager runs max_to_keep=1, so at the default nothing below step
    # 5,000 is ever permanent and a 4,000-step run ends with exactly ONE checkpoint on disk --
    # which is how r1 ended up with only step 1000 to evaluate. This keeps 1k/2k/3k/4k (42 GB
    # each) alongside the rolling latest.
    TrainConfig(
        name="pi05_clean_spill_dagger_v3_6gpu",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_dagger_mix50_v3",
            # Pinned to the ORIGINAL asset, as in _v1/_v2: a fresh repo_id has no stats of its
            # own, assets_dir defaulting to this config's name would be swallowed by
            # _load_norm_stats as a FileNotFoundError and train UNNORMALIZED, and recomputing
            # from correction-heavy frames would move pi0.5's quantiles out from under an
            # already-trained action head. Do not run compute_norm_stats.py for this config.
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1.73e-5,
            decay_steps=4_000,
            decay_lr=1e-6,
        ),
        num_train_steps=4_000,
        batch_size=96,
        # NOT optional -- see the _v2_8gpu comment above: pure DP (fsdp_devices=1) replicates the
        # ~37.5 GB train_state on every device and OOM'd, while sharding it 2-way halves it.
        fsdp_devices=2,
        save_interval=250,
        keep_period=1_000,
        val_fraction=0.05,
        val_interval=100,
    ),
    #
    # THE SHORT FORM OF THE ABOVE, and the one to actually use. Added 2026-09-14 after the 4,000-
    # step run finished, because its val curve says the step budget every config in this family
    # inherits is roughly 10x too long for this round. Measured, on 995 held-out frames:
    #
    #   step  100     200     300     400     600    1000    2000    3000    3900
    #   val  0.0372  0.0360  0.0369  0.0400  0.0442  0.0500  0.0682  0.0793  0.0876
    #
    # while train loss fell 0.0284 -> 0.0031. That is a clean overfit: the minimum is at ~200
    # steps = 19.2k samples = UNDER ONE EPOCH of the 20,529-row mixture, and by 3,900 val is 2.4x
    # its minimum. The 18-21 "epochs" the family is sized to is simply the wrong target here.
    #
    # THE VAL SPLIT IS NOT A DEMO-ONLY SPLIT, which is what makes that reading safe: openpi holds
    # out episodes {26, 29, 33, 55} of 77 (seeded permutation, seed=42), and the mixture writes
    # the 51 correction takes first, so THREE of the four are held-out DAgger takes and one is a
    # demo. The rise is failure to generalize to unseen corrections, not just drift off the demos.
    #
    # So: 400 steps, cosine-annealed to 1e-6 across those 400 rather than stopped mid-schedule at
    # step 200 of a 4,000-step decay (the long run's step-200 weights are NOT this run's step-200
    # weights -- there the LR was still near peak). warmup 50, not 100, because 100 of 400 steps
    # spent warming up is a quarter of the run. save_interval=50 with keep_period=100 keeps
    # 100/200/300/399 permanently, which brackets the measured minimum; every kept checkpoint is
    # 42 GB, which is the reason not to keep all eight.
    #
    # STILL WORTH TESTING, and not tested here: whether the early minimum means "too many steps"
    # or "too much LR". peak_lr is the sqrt-scaled 1.73e-5; a lower peak over more steps may find
    # a better minimum than 0.0360. Also note r1's spill val bottomed at 250 and its fine-tune was
    # a rollout WASH, so a val minimum is a checkpoint-selection signal, not evidence of a
    # behavioural win -- that still takes the paired anchor eval.
    TrainConfig(
        name="pi05_clean_spill_dagger_v3_6gpu_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_dagger_mix50_v3",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=100,
        val_fraction=0.05,
        # 50, not 100: the whole run is 400 steps, and the curve above is flat enough near its
        # minimum (0.0360-0.0372 over 100-300) that 100-step resolution cannot separate them.
        val_interval=50,
    ),
    #
    # Agent-DAgger baseline on clean spill (2026-11-16): the SAME recipe as the human arm's
    # pi05_clean_spill_dagger_v3_6gpu_short (same init, steps, batch, LR, pinned norm stats),
    # only the corrections differ -- an LLM agent intervened instead of a SpaceMouse operator
    # (open-world scripts/agent_dagger.py, registry task final_tri_spill_agent). keep_period ==
    # save_interval so every 50-step checkpoint survives (the human run lost its step-150 min).
    TrainConfig(
        name="pi05_clean_spill_agent_dagger_v1_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_agent_dagger_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    #
    # Agent-DAgger, same recipe as _v1 / the human arm (pi05_clean_spill_dagger_v3_6gpu_short).
    # r2 = v3 agent round (mug grasps commanded geometrically), reviewer + geometric cuts.
    TrainConfig(
        name="pi05_clean_spill_agent_dagger_v2_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_agent_dagger_mix50_v2",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    # r3 = same raw v3 takes, human-reviewed curation (open-world registry final_tri_spill_agent r3).
    TrainConfig(
        name="pi05_clean_spill_agent_dagger_v3_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_agent_dagger_mix50_v3",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    # r4 = r3 minus the pre-takeover policy blocks (THE trained agent arm; open-world registry r4).
    TrainConfig(
        name="pi05_clean_spill_agent_dagger_v4_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_agent_dagger_mix50_v4",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    # r5 = r3 + agent grasps trimmed to the inward insertion (no back-off) (open-world registry r5).
    TrainConfig(
        name="pi05_clean_spill_agent_dagger_v5_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_agent_dagger_mix50_v5",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    # r6 = r5 + no-op intervener blocks cut out (open-world registry r6).
    TrainConfig(
        name="pi05_clean_spill_agent_dagger_v6_short",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_agent_dagger_mix50_v6",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    # >>> WM-DAgger clean spill (2026-12-15) >>>
    # WM-DAgger (world-model recovery trajectories, no policy in the loop; open-world
    # scripts/wm_dagger/spill_*.py): 2 kept out-and-back recovery episodes per final_tri_clean_spill
    # TRAIN init, rendered in the student_bkv WM, + real demo continuation; mixed 50/50 with demos.
    # Same recipe as pi05_clean_spill_agent_dagger_v4_short. NOTE the name has no "_dagger" token, so
    # the SageMaker launcher does NOT force --base-params: always pass
    # --base-params pi05_clean_spill_v2_3999/params.
    TrainConfig(
        name="pi05_clean_spill_wmdagger_v1",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/clean_spill_wmdagger_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_clean_spill",
                                asset_id="tri/clean_spill_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_clean_spill_v2_3999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=400,
            decay_lr=1e-6,
        ),
        num_train_steps=400,
        batch_size=96,
        fsdp_devices=2,
        save_interval=50,
        keep_period=50,
        val_fraction=0.05,
        val_interval=50,
    ),
    # <<< WM-DAgger clean spill <<<
    # >>> WM-DAgger pack lunch (2026-12-15) >>>
    # WM-DAgger on pack lunch (open-world scripts/wm_dagger/pack_*.py, ~/wm_dagger/pack/): 62 kept out-and-back
    # recovery episodes (2 per tri_pack_lunch TRAIN init, one arm perturbed 5-10 cm, rendered in DMD25) + the real
    # demo continuation, mixed 50/50 with demos (test-init source episodes excluded). Init = pi0.5 pre0911 @10000
    # (the pack-lunch DAgger base; config pi05_pack_lunch, which lives in ~/workspace/openpi). Norm stats pinned to
    # assets/pi05_pack_lunch (a byte copy of ~/workspace/openpi/assets/pi05_pack_lunch == the checkpoint's own).
    # No pack-lunch DAgger fine-tune exists yet, so the recipe is the clean-spill DAgger one (LR, warmup, batch 96,
    # cosine) with the step budget scaled to the SAME ~2.15 epochs: spill 400 x 96 over ~17.9k rows -> pack ~57k rows.
    # Name has no "_dagger" token: always pass --base-params pi05_pack_lunch_pre0911_10000/params.
    TrainConfig(
        name="pi05_pack_lunch_wmdagger_v1",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/pack_lunch_wmdagger_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_pack_lunch",
                                asset_id="tri/pack_lunch_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_pack_lunch_pre0911_10000/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=1300,
            decay_lr=1e-6,
        ),
        num_train_steps=1300,
        batch_size=96,
        fsdp_devices=8,
        save_interval=100,
        keep_period=100,
        val_fraction=0.05,
        val_interval=100,
    ),
    # <<< WM-DAgger pack lunch <<<
    # >>> Agent-DAgger pack lunch (2026-12-16) >>>
    # LLM agent-DAgger on pack lunch (open-world scripts/agent_dagger_pack9.py, ~/agent_dagger_pack_v7/takes/full): 2 takes
    # on each of the 31 tri_pack_lunch TRAIN inits, pi0.5 pre0911@10000 corrected by the v9 agent inside the ft2k_50 WM
    # (policy blocks + agent blocks, rewound failures baked out), converted with convert_dagger_to_lerobot's own rows,
    # mixed 50/50 by rows with real demos (test-init source episodes excluded; demos cycled to reach 50/50).
    # Built by scripts/wm_dagger/pack_agentdagger_build.py. Recipe = pi05_pack_lunch_wmdagger_v1 (LR, warmup, bs96,
    # pinned norm stats), steps sized to ~3 epochs of the mix (overnight brief); save + val every 100, every save kept.
    # Name has no "_dagger" token: always pass --base-params pi05_pack_lunch_pre0911_10000/params.
    TrainConfig(
        name="pi05_pack_lunch_agentdagger_v1",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/pack_lunch_agentdagger_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_pack_lunch",
                                asset_id="tri/pack_lunch_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_pack_lunch_pre0911_10000/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=50,
            peak_lr=1.73e-5,
            decay_steps=2400,
            decay_lr=1e-6,
        ),
        num_train_steps=2400,
        batch_size=96,
        fsdp_devices=8,
        save_interval=100,
        keep_period=100,
        val_fraction=0.05,
        val_interval=100,
    ),
    # <<< Agent-DAgger pack lunch <<<
    # >>> WM-DAgger bike rotor (2026-12-15) >>>
    # WM-DAgger on bike rotor (open-world scripts/wm_dagger/bike_*.py, ~/wm_dagger/bike/): 60 kept out-and-back recovery
    # episodes (2 per source: 28 successful teleop demos + the 2 successful tri_bike_rotor train rollouts 12/19; one arm
    # perturbed 5-10 cm in free space, rendered in the LBM ach_cont_4500 WM) + 40 real continuation rows, mixed 50/50 with
    # teleop demos. Recipe = pi05_bike_rotor_dagger (the most recent bike pi0.5 fine-tune): init v5, 2000 x 32, cosine
    # 1e-5 / warmup 100; only saves are denser (every 250, kept) because round 1 lost everything after step 1000.
    # Name has no "_dagger" token: always pass --base-params pi05_bike_rotor_v5/params.
    TrainConfig(
        name="pi05_bike_rotor_wmdagger_v1",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/bike_rotor_wmdagger_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_bike_rotor",
                                asset_id="tri/bike_rotor_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_bike_rotor_v5/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=2_000,
            decay_lr=1e-6,
        ),
        num_train_steps=2_000,
        batch_size=32,
        fsdp_devices=2,
        save_interval=250,
        keep_period=250,
        val_fraction=0.05,
        val_interval=250,
    ),
    # <<< WM-DAgger bike rotor <<<
    # >>> agent-DAgger bike rotor (v2.9) >>>
    # Same recipe as pi05_bike_rotor_wmdagger_v1 (pinned v5 norm stats, init v5@29999), 50/50 mix with teleop demos.
    # vA = 30 train inits x 2 continuous P1->P2 rollouts; vB = 30 WM-DAgger sources x 2 x (P1, P2, P3).
    # Steps = ~3 epochs of the mix at bs32; keep_period == save_interval so every checkpoint is kept.
    TrainConfig(
        name="pi05_bike_rotor_agentdagger_vA_v1",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/bike_rotor_agentdagger_vA_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_bike_rotor",
                                asset_id="tri/bike_rotor_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_bike_rotor_v5/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=5_200,
            decay_lr=1e-6,
        ),
        num_train_steps=5_200,
        batch_size=32,
        fsdp_devices=2,
        save_interval=260,
        keep_period=260,
        val_fraction=0.05,
        val_interval=260,
    ),
    TrainConfig(
        name="pi05_bike_rotor_agentdagger_vB_v1",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/bike_rotor_agentdagger_vB_mix50_v1",
            assets=AssetsConfig(assets_dir="assets/pi05_bike_rotor",
                                asset_id="tri/bike_rotor_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_DAGGER_POLICIES + "pi05_bike_rotor_v5/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=7_600,
            decay_lr=1e-6,
        ),
        num_train_steps=7_600,
        batch_size=32,
        fsdp_devices=2,
        save_interval=380,
        keep_period=380,
        val_fraction=0.05,
        val_interval=380,
    ),
    # <<< agent-DAgger bike rotor (v2.9) <<<
    #
    # Policy DAgger on breakfast table. Same recipe again; see pi05_bike_rotor_dagger for the
    # reasoning behind the pinned assets and the non-base weight_loader.
    #
    # The step budget is copied from the other two rather than sized on the data, because no
    # breakfast round is collected yet: 2k x 32 was right for their ~3.6k-frame mix50 rounds
    # (~112 steps/epoch, so ~18 epochs). A much larger round wants proportionally more steps
    # -- read the val loss rather than assuming 2k transfers.
    TrainConfig(
        name="pi05_breakfast_table_dagger",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16),
        data=LeRobotBikeRotorDataConfig(
            repo_id="tri/breakfast_table_dagger_mix50",
            assets=AssetsConfig(assets_dir="assets/pi05_breakfast_table",
                                asset_id="tri/breakfast_table_cartesian"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            _DAGGER_POLICIES + "pi05_breakfast_table_v1_29999/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-5,
            decay_steps=2_000,
            decay_lr=1e-6,
        ),
        num_train_steps=2_000,
        batch_size=32,
        save_interval=500,
        val_fraction=0.05,
        val_interval=250,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
