"""Generate the fixed packed-model accuracy cases, including all projection masks."""
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY


@GENERATOR_REGISTRY.register("generator_mega_gdn_prefill")
class MegaGdnPrefillGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        self.index = 0
        self.cases = [
            (35, 1, 1, 0, 1), (397, 0, 0, 2, 33),
            (27, 7, 0, 2, 33), (35, 1, 1, 1, 257),
            *((35, mask, layout, 1, 31 + (layout * 8 + mask) % 3) for layout in range(2) for mask in range(8)),
            (35, 1, 1, 1, 1025), (397, 0, 0, 8193, 33),
        ]

    def after_case_config(self, case_config):
        index = self.index % len(self.cases)
        self.index += 1
        for attr, value in zip(case_config.inputs, (*self.cases[index], 833 + index)):
            attr.range_values = value
        return case_config
