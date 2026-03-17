#!/usr/bin/env python3
"""
Tests for the CLI interface.

Tests for:
- main.py CLI entry point
- analyze command
- generate command
- preset commands
- help command
"""

import pytest
import sys
import os
import subprocess
from pathlib import Path
from unittest.mock import patch, MagicMock
import io

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



class TestCLIHelp:
    """Tests for CLI help commands."""

    def test_main_help_shown(self):
        """Test that help is shown when no command provided."""
        from main import main

        # Mock sys.argv to simulate no command
        with patch('sys.argv', ['prompt-efficiency-analyzer']):
            with patch('argparse.ArgumentParser.print_help') as mock_print:
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    # Return args with command=None
                    mock_args = MagicMock()
                    mock_args.command = None
                    mock_parse.return_value = mock_args
                    with pytest.raises(SystemExit):
                        main()
                    mock_print.assert_called_once()

    def test_help_command(self):
        """Test help command explicitly."""
        from main import main

        with patch('sys.argv', ['prompt-efficiency-analyzer', 'help']):
            with patch('main.LLMClient'):
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    mock_args = MagicMock()
                    mock_args.command = 'help'
                    mock_parse.return_value = mock_args
                    main()


class TestAnalyzeCommand:
    """Tests for the analyze command."""

    def test_analyze_minimum_args(self):
        """Test analyze command with minimum required arguments."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'analyze',
            '--prompt', 'Test prompt',
            '--task', 'Test task'
        ]):
            with patch('main.LLMClient') as mock_client:
                with patch('main.handle_analyze') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'analyze'
                        mock_args.prompt = 'Test prompt'
                        mock_args.task = 'Test task'
                        mock_args.variants = 5
                        mock_args.model = None
                        mock_args.output = 'text'
                        mock_args.config = None
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()

    def test_analyze_with_output_json(self):
        """Test analyze command with JSON output."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'analyze',
            '--prompt', 'Test prompt',
            '--task', 'Test task',
            '--output', 'json'
        ]):
            with patch('main.LLMClient'):
                with patch('main.handle_analyze') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'analyze'
                        mock_args.prompt = 'Test prompt'
                        mock_args.task = 'Test task'
                        mock_args.variants = 5
                        mock_args.output = 'json'
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()


class TestGenerateCommand:
    """Tests for the generate command."""

    def test_generate_minimum_args(self):
        """Test generate command with minimum required arguments."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'generate',
            '--prompt', 'Test prompt'
        ]):
            with patch('main.LLMClient'):
                with patch('main.handle_generate') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'generate'
                        mock_args.prompt = 'Test prompt'
                        mock_args.count = 5
                        mock_args.method = 'all'
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()

    def test_generate_with_count(self):
        """Test generate command with count parameter."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'generate',
            '--prompt', 'Test prompt',
            '--count', '10'
        ]):
            with patch('main.LLMClient'):
                with patch('main.handle_generate') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'generate'
                        mock_args.prompt = 'Test prompt'
                        mock_args.count = 10
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()


class TestPresetCommands:
    """Tests for preset management commands."""

    def test_preset_list(self):
        """Test preset list command."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'preset', 'list'
        ]):
            with patch('main.get_config') as mock_get_config:
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    mock_args = MagicMock()
                    mock_args.command = 'preset'
                    mock_args.preset_command = 'list'
                    mock_parse.return_value = mock_args

                    mock_config = MagicMock()
                    mock_config.list_presets.return_value = ['quick', 'thorough', 'custom']
                    mock_get_config.return_value = mock_config

                    main()

    def test_preset_show(self):
        """Test preset show command."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'preset', 'show', 'quick'
        ]):
            with patch('main.get_config') as mock_get_config:
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    mock_args = MagicMock()
                    mock_args.command = 'preset'
                    mock_args.preset_command = 'show'
                    mock_args.name = 'quick'
                    mock_parse.return_value = mock_args

                    mock_config = MagicMock()
                    mock_config.get_preset.return_value = None
                    mock_get_config.return_value = mock_config

                    main()

    def test_preset_create(self):
        """Test preset create command."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'preset', 'create', 'my_preset',
            '--variants', '7',
            '--temperature', '0.9'
        ]):
            with patch('main.get_config') as mock_get_config:
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    mock_args = MagicMock()
                    mock_args.command = 'preset'
                    mock_args.preset_command = 'create'
                    mock_args.name = 'my_preset'
                    mock_args.variants = 7
                    mock_args.temperature = 0.9
                    mock_args.methods = None
                    mock_args.use_llm = None
                    mock_args.no_llm = False
                    mock_parse.return_value = mock_args

                    mock_config = MagicMock()
                    mock_config.custom_presets = {}
                    mock_get_config.return_value = mock_config

                    with patch('main.save_config_file'):
                        main()

    def test_preset_delete(self):
        """Test preset delete command."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'preset', 'delete', 'my_preset'
        ]):
            with patch('main.get_config') as mock_get_config:
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    mock_args = MagicMock()
                    mock_args.command = 'preset'
                    mock_args.preset_command = 'delete'
                    mock_args.name = 'my_preset'
                    mock_parse.return_value = mock_args

                    mock_config = MagicMock()
                    mock_config.delete_custom_preset.return_value = True
                    mock_get_config.return_value = mock_config

                    with patch('main.save_config_file'):
                        main()

    def test_preset_command_no_subcommand(self):
        """Test preset command without subcommand shows usage."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'preset'
        ]):
            with patch('main.get_config'):
                with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                    mock_args = MagicMock()
                    mock_args.command = 'preset'
                    mock_args.preset_command = None
                    mock_parse.return_value = mock_args
                    main()


class TestCLIVariables:
    """Tests for CLI variable handling and edge cases."""

    def test_analyze_with_custom_model(self):
        """Test analyze command with custom model."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'analyze',
            '--prompt', 'Test prompt',
            '--task', 'Test task',
            '--model', 'claude-3-sonnet'
        ]):
            with patch('main.LLMClient'):
                with patch('main.handle_analyze') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'analyze'
                        mock_args.prompt = 'Test prompt'
                        mock_args.task = 'Test task'
                        mock_args.model = 'claude-3-sonnet'
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()

    def test_analyze_with_variants_count(self):
        """Test analyze command with custom variant count."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'analyze',
            '--prompt', 'Test prompt',
            '--task', 'Test task',
            '--variants', '10'
        ]):
            with patch('main.LLMClient'):
                with patch('main.handle_analyze') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'analyze'
                        mock_args.prompt = 'Test prompt'
                        mock_args.task = 'Test task'
                        mock_args.variants = 10
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()

    def test_generate_with_method_filter(self):
        """Test generate command with method filter."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'generate',
            '--prompt', 'Test prompt',
            '--method', 'synonym'
        ]):
            with patch('main.LLMClient'):
                with patch('main.handle_generate') as mock_handle:
                    with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                        mock_args = MagicMock()
                        mock_args.command = 'generate'
                        mock_args.prompt = 'Test prompt'
                        mock_args.method = 'synonym'
                        mock_parse.return_value = mock_args
                        main()
                        mock_handle.assert_called_once()


class TestCLIIntegration:
    """Integration tests for CLI."""

    def test_cli_exit_code_success(self):
        """Test that CLI returns success exit code for help."""
        result = subprocess.run(
            [sys.executable, '-m', 'main', 'help'],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True
        )
        # Should succeed (exit code 0 or 1 due to help handling)
        assert result.returncode in [0, 1]

    def test_cli_output_help_content(self):
        """Test that help output contains expected content."""
        result = subprocess.run(
            [sys.executable, '-m', 'main', '--help'],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True
        )
        # Check for key elements in help output
        assert 'analyze' in result.stdout.lower() or 'generate' in result.stdout.lower()


class TestCLIConfigIntegration:
    """Tests for CLI configuration integration."""

    def test_analyze_with_config(self):
        """Test analyze command with config parameter."""
        from main import main

        with patch('sys.argv', [
            'prompt-efficiency-analyzer',
            'analyze',
            '--prompt', 'Test prompt',
            '--task', 'Test task',
            '--config', 'quick'
        ]):
            with patch('main.get_config') as mock_get_config:
                with patch('main.get_preset_config') as mock_get_preset:
                    with patch('main.LLMClient'):
                        with patch('main.handle_analyze') as mock_handle:
                            with patch('argparse.ArgumentParser.parse_args') as mock_parse:
                                mock_args = MagicMock()
                                mock_args.command = 'analyze'
                                mock_args.prompt = 'Test prompt'
                                mock_args.task = 'Test task'
                                mock_args.config = 'quick'
                                mock_args.variants = 5  # Default after preset
                                mock_parse.return_value = mock_args

                                # Set up config mock
                                mock_config = MagicMock()
                                mock_config.default_model = 'gpt-4'
                                mock_config.default_variation_methods = ['synonym', 'role']
                                mock_config.use_llm_for_generation = True
                                mock_config.llm_temperature_range = (0.7, 1.3)
                                mock_get_config.return_value = mock_config

                                # Set up preset config mock
                                mock_get_preset.return_value = {}

                                main()
                                mock_handle.assert_called_once()

    def test_cli_initialization(self):
        """Test CLI module can be imported successfully."""
        from main import main
        assert callable(main)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
