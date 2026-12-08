from copy import deepcopy

import jsonschema
import pytest

from supply.decoder_schema import decoder_schema
from supply.ir import IR


def test_decoder_conversion_preserves_input_and_enum_semantics():
    original = IR.model_json_schema()
    frozen = deepcopy(original)
    adapted = decoder_schema(original)
    assert original == frozen
    jsonschema.Draft202012Validator.check_schema(adapted)
    enum_schema = decoder_schema({"type": "string", "enum": ["min", "max"]})
    jsonschema.validate("min", enum_schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate("unsupported", enum_schema)


def test_relaxed_decoder_does_not_replace_application_validation():
    original = {
        "type": "object",
        "properties": {"name": {"type": "string", "pattern": "^x[0-9]+$"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    adapted = decoder_schema(original)
    invalid = {"name": "invalid-name"}
    jsonschema.validate(invalid, adapted)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(invalid, original)

