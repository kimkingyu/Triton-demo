"""预先固定的 Attention 对照设计；不搜索、不排名、不自动修改默认配置。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionConfig:
    name: str
    block_q: int
    block_k: int
    num_warps: int
    num_stages: int

    def parameters(self) -> dict[str, int]:
        """传给现有 Triton 包装函数的编译参数，不包含实验标签。"""
        return {
            "block_q": self.block_q,
            "block_k": self.block_k,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
        }


ATTENTION_EXPERIMENTS = {
    # 保留上一阶段的 Q 分块对照和实现名称。
    "query": (
        AttentionConfig("triton_q32", 32, 32, 4, 1),
        AttentionConfig("triton_q64", 64, 32, 4, 1),
    ),
    # 2 x 2 固定因子实验：比较一对配置时只改变 K 或 stages。
    "k-stages": (
        AttentionConfig("triton_q32_k32_s1", 32, 32, 4, 1),
        AttentionConfig("triton_q32_k64_s1", 32, 64, 4, 1),
        AttentionConfig("triton_q32_k32_s2", 32, 32, 4, 2),
        AttentionConfig("triton_q32_k64_s2", 32, 64, 4, 2),
    ),
}


# 每个对照只允许一个参数不同，编译产物按这些配对生成 diff。
K_STAGE_PAIRS = (
    ("k_at_s1", "triton_q32_k32_s1", "triton_q32_k64_s1", "block_k"),
    ("k_at_s2", "triton_q32_k32_s2", "triton_q32_k64_s2", "block_k"),
    ("stages_at_k32", "triton_q32_k32_s1", "triton_q32_k32_s2", "num_stages"),
    ("stages_at_k64", "triton_q32_k64_s1", "triton_q32_k64_s2", "num_stages"),
)


def get_attention_configs(experiment: str) -> tuple[AttentionConfig, ...]:
    try:
        return ATTENTION_EXPERIMENTS[experiment]
    except KeyError as exc:
        raise ValueError(f"Unknown fixed experiment: {experiment!r}") from exc
