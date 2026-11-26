"""JSON-schema constraints for Inkling's custom token sampling loop."""

import json

from jsonschema import Draft202012Validator, ValidationError
from lmformatenforcer import JsonSchemaParser, TokenEnforcer
from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData


def validate_format(value):
    if not isinstance(value, dict):
        raise ValueError("response_format must be an object.")
    kind = value.get("type")
    if kind == "text":
        if set(value) != {"type"}:
            raise ValueError("Text response_format only accepts type.")
        return {"type": "text"}
    if kind == "json_object":
        if set(value) != {"type"}:
            raise ValueError("json_object response_format only accepts type.")
        return {"type": "json_object", "schema": {"type": "object"}}
    if kind != "json_schema" or set(value) != {"type", "json_schema"}:
        raise ValueError("response_format must specify text, json_object, or json_schema.")
    info = value["json_schema"]
    if not isinstance(info, dict) or set(info) - {"name", "description", "schema", "strict"}:
        raise ValueError("json_schema must include a name and a schema.")
    if not isinstance(info.get("name"), str) or not info["name"] or len(info["name"]) > 64:
        raise ValueError("json_schema.name must be a non-empty name of at most 64 characters.")
    if "strict" in info and not isinstance(info["strict"], bool):
        raise ValueError("json_schema.strict must be a boolean.")
    schema = info.get("schema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("The root JSON schema must have type object.")
    def check_refs(node):
        if isinstance(node, dict):
            ref = node.get("$ref")
            if ref is not None and (not isinstance(ref, str) or not ref.startswith("#/$defs/")):
                raise ValueError("Only local #/$defs/ references are supported.")
            for child in node.values():
                check_refs(child)
        elif isinstance(node, list):
            for child in node:
                check_refs(child)
    check_refs(schema)
    try:
        Draft202012Validator.check_schema(schema)
        JsonSchemaParser(schema)
    except Exception as exc:
        raise ValueError(f"Invalid or unsupported JSON schema: {exc}") from exc
    return {"type": "json_schema", "schema": schema}


def build_tokenizer_data(tokenizer):
    """Build token metadata without LMFE's Transformers 4-only integration."""
    base = tokenizer.encode("0")[-1]
    special = set(tokenizer.all_special_ids)
    ids = [index for index in range(len(tokenizer)) if index not in special]
    tokens = []
    for start in range(0, len(ids), 4096):
        batch = ids[start:start + 4096]
        after = tokenizer.batch_decode([[base, index] for index in batch], clean_up_tokenization_spaces=False)
        direct = tokenizer.batch_decode([[index] for index in batch], clean_up_tokenization_spaces=False)
        tokens.extend((index, combined[1:], len(combined[1:]) > len(single))
                      for index, combined, single in zip(batch, after, direct))

    def decode(sequence):
        return tokenizer.decode(sequence, clean_up_tokenization_spaces=False).rstrip("\ufffd")

    return TokenEnforcerTokenizerData(tokens, decode, tokenizer.eos_token_id, False, len(tokenizer))


def make_enforcer(data, schema):
    return TokenEnforcer(data, JsonSchemaParser(schema))


def validate_output(text, schema):
    def reject_non_finite(value):
        raise ValueError(f"{value} is not a valid JSON number")

    try:
        # Python accepts NaN and Infinity by default, but they are not JSON.
        value = json.loads(text, parse_constant=reject_non_finite)
        Draft202012Validator(schema).validate(value)
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"The generated response did not satisfy the requested JSON schema: {exc}") from exc
    return value
