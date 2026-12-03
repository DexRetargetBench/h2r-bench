import ast

from omegaconf import OmegaConf
import pytest

from h2r_bench.preprocess.config import preprocess_directory
from h2r_bench.preprocess.config import check_keys, compose_config, configuration_history
from h2r_bench.preprocess.physics import validate_inertia
from h2r_bench.preprocess.scene import validate_settings, validate_structure

VERSION = "v0.1"  # Tests name one suite version explicitly.


@pytest.mark.parametrize('profile', OmegaConf.load(
    preprocess_directory(VERSION) / 'oakink2/sequences.yaml').included)
def test_selected_profiles_compose_complete_physics_and_preserve_stage_windows(profile):
    config = OmegaConf.to_container(compose_config(VERSION, [
        f'+oakink2/sequences@_global_={profile}']), resolve=True)
    check_keys(config)
    validate_settings(config['scene'])
    validate_structure(config['physical'])
    if config['support']['rest_checks_enabled']:
        assert config['support']['rest_checks']
    # The task window lies in the annotated stage; a crop is the authored relative time span.
    task = config['evidence']['task']
    spans = [s for s in ast.literal_eval(task['program_key']) if s]
    envelope = [min(s[0] for s in spans), max(s[1] for s in spans)]
    if crop := task.get('crop'):
        assert [config['start'], config['end']] == crop['source_frame_range']
        assert envelope[0] <= config['start'] < config['end'] <= envelope[1]
        assert config['start'] == envelope[0] + round(crop['relative_time_s'][0] * crop['source_hz'])
        assert config['end'] == envelope[0] + round(crop['relative_time_s'][1] * crop['source_hz']) + 1
    else:
        assert [config['start'], config['end']] == envelope
    assert task['stage_index'] == int(profile.rsplit('__st', 1)[1])
    bodies = config['physical']['bodies']
    retained = [b['source_id'] for b in bodies.values()]
    selection = config['evidence']['selection']
    expected = selection.get('retained_source_ids',
                             selection['interaction_source_ids'] + selection.get('support_source_ids', []))
    assert sorted(retained) == sorted(set(expected))
    assert not set(retained) & set(config['physical']['excluded_source_ids'])
    history = configuration_history(config)['fields']
    for name, body in bodies.items():
        validate_inertia(body)
        assert history[f'physical.bodies.{name}.mass_kg'][-1]['layer'] == 'object'
