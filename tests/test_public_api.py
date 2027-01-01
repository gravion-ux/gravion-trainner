import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import gravion_trainner


class GravionTrainnerPublicApiTests(unittest.TestCase):
    def test_the_package_exposes_a_version(self):
        self.assertTrue(gravion_trainner.__version__)

    def test_the_package_exposes_the_public_api(self):
        for name in ("load_dataset", "evaluate", "score_output", "OpenAICompatibleClient", "EvalCase"):
            self.assertIn(name, gravion_trainner.__all__)
            self.assertTrue(hasattr(gravion_trainner, name))

    def test_the_exported_functions_are_the_evaluator_module_functions(self):
        from gravion_trainner.evaluator import (
            EvalCase,
            OpenAICompatibleClient,
            evaluate,
            load_dataset,
            score_output,
        )
        self.assertIs(gravion_trainner.load_dataset, load_dataset)
        self.assertIs(gravion_trainner.evaluate, evaluate)
        self.assertIs(gravion_trainner.score_output, score_output)
        self.assertIs(gravion_trainner.OpenAICompatibleClient, OpenAICompatibleClient)
        self.assertIs(gravion_trainner.EvalCase, EvalCase)


class GravionTrainnerProjectSpecTests(unittest.TestCase):
    def test_project_specs_normalize_text_and_capabilities(self):
        from gravion_trainner.projects import ProjectSpec

        project = ProjectSpec(
            name=" gravion-ai ",
            role=" core_ai ",
            description=" Modular platform. ",
            capabilities=[" chat ", "coder"],
        )
        self.assertEqual(project.name, "gravion-ai")
        self.assertEqual(project.capabilities, ("chat", "coder"))
        self.assertEqual(project.to_dict()["capabilities"], ["chat", "coder"])
        # Whitespace runs inside a capability collapse
        # the way they fold in intent and route names,
        # so the stored spelling names the capability
        # itself instead of its spacing.
        spaced = ProjectSpec(
            name="gravion-ai",
            role="core_ai",
            description="Platform.",
            capabilities=[" web  search "],
        )
        self.assertEqual(spaced.capabilities, ("web search",))
        # Identity fields fold the same way: internal
        # whitespace runs collapse and decomposed
        # accents compose, so one project keeps one
        # spelling.
        folded = ProjectSpec(
            name="gravion  ai",
            role="core  ai",
            description="Modular  platform.",
            capabilities=("chat",),
        )
        self.assertEqual(folded.name, "gravion ai")
        self.assertEqual(folded.role, "core ai")
        self.assertEqual(folded.description, "Modular platform.")
        accented = ProjectSpec(
            name="cafe\u0301",
            role="core_ai",
            description="Platform.",
            capabilities=("chat",),
        )
        self.assertEqual(accented.name, "caf\u00e9")

    def test_project_specs_reject_blank_or_repeated_capabilities(self):
        from gravion_trainner.projects import ProjectSpec

        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("chat", "CHAT"))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", (" ",))
        # Capabilities differing only by whitespace runs
        # or canonical spelling name one capability
        # twice, as case-variant intent names do.
        with self.assertRaises(ValueError):
            ProjectSpec(
                "gravion-ai", "core_ai", "Platform.", ("web  search", "web search")
            )
        with self.assertRaises(ValueError):
            ProjectSpec(
                "gravion-ai", "core_ai", "Platform.", ("cafe\u0301", "caf\u00e9")
            )

    def test_project_specs_reject_invisible_characters(self):
        from gravion_trainner.projects import ProjectSpec

        # A zero-width or control character is
        # invisible in listings, so a name or
        # capability carrying one could impersonate
        # a clean spelling while comparing as a
        # different project.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\u200b-ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("ch\u0007at",))
        # A lone surrogate cannot be written back as
        # UTF-8 and a line separator breaks listings:
        # both are invisible in the same way.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\ud800-ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("ch\u2028at",))


    def test_project_specs_reject_path_separators_in_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # A separator splits one identity into path
        # segments wherever identities join report
        # paths, so name, role and capability
        # identities reject it; the free-text
        # description keeps its slashes.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion/ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core\\ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web/search",))
        described = ProjectSpec(
            "gravion-ai", "core_ai", "Chat/support platform.", ("chat",)
        )
        self.assertEqual(described.description, "Chat/support platform.")

    def test_project_specs_reject_dot_segments_and_punctuation_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # A bare dot segment resolves as a
        # directory wherever identities join
        # paths, and punctuation alone names
        # nothing; lettered identities and the
        # free-text description stay valid.
        with self.assertRaises(ValueError):
            ProjectSpec("..", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", ".", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("..",))
        with self.assertRaises(ValueError):
            ProjectSpec("---", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("***",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform.", ("web-search",)
        )
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_reserved_and_dot_edged_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # A reserved device name opens the device
        # instead of a file, a leading dot hides
        # the identity as a dotfile, and a trailing
        # dot is stripped by some filesystems;
        # lettered identities and the free-text
        # description stay valid.
        with self.assertRaises(ValueError):
            ProjectSpec("CON", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "nul.txt", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("com1",))
        with self.assertRaises(ValueError):
            ProjectSpec(".gravion-ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai.", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("chat.",))
        valid = ProjectSpec(
            "console-ai", "core_ai", "Platform.", ("web.search",)
        )
        self.assertEqual(valid.name, "console-ai")
        self.assertEqual(valid.capabilities, ("web.search",))

    def test_project_specs_reject_colon_and_wildcard_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # A colon splits an identity into a drive
        # or stream name, and a glob wildcard
        # matches other identities in search
        # patterns; lettered identities and the
        # free-text description stay valid.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion:ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core:ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web:search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion*", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core?ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web*",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform: chat?", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform: chat?")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_bracket_globs_and_shell_metacharacters(self):
        from gravion_trainner.projects import ProjectSpec

        # A bracket expression matches either letter
        # in a search pattern instead of naming one
        # identity, and a shell metacharacter splits
        # an identity into separate commands wherever
        # identities join command lines; the free-text
        # description keeps both.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion[ab]", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web[12]",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion;ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core|ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web$search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web>search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform; chat [beta]?", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform; chat [beta]?")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_flag_and_quote_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): a leading
        # hyphen was accepted and reads as a command
        # flag wherever identities join command
        # lines, and a quote splits one identity
        # into quoted and unquoted parts there and
        # in quoted report fields. Internal hyphens
        # and the free-text description stay valid.
        with self.assertRaises(ValueError):
            ProjectSpec("-gravion", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "-core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("-chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("grav'ion", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", 'core"ai', "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ('web"search',))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform's \"chat\" - beta", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform's \"chat\" - beta")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_shell_grouping_and_expansion_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): parentheses
        # and braces were accepted and group or
        # expand shell words wherever identities join
        # command lines, and a leading tilde or a
        # word-start hash expands or comments out
        # the rest of the line there. The free-text
        # description keeps its punctuation.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion(ai)", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core{ai}", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web{search}",))
        with self.assertRaises(ValueError):
            ProjectSpec("~gravion", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core #ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("#chat",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform (beta) {chat} ~ #notes", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform (beta) {chat} ~ #notes")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_history_and_assignment_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): an
        # exclamation mark expands shell history
        # and an equals sign splits key-value
        # fields wherever identities join command
        # lines or assignments. The free-text
        # description keeps its punctuation.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion!ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core=ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web!search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web=search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform! Mode=chat", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform! Mode=chat")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_format_and_list_separator_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): a percent
        # sign starts a format substitution and a
        # comma separates list entries wherever
        # identities join format strings or
        # comma-separated report fields. The
        # free-text description keeps its
        # punctuation.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion%ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core,ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web%search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web,search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform 100%, chat first", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform 100%, chat first")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_address_and_encoded_space_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): an at
        # sign splits an identity into a name
        # and a host and a plus sign decodes to
        # a space wherever identities join
        # addresses or encoded fields. The
        # free-text description keeps its
        # punctuation.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion@ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core+ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web@search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web+search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform @ home, chat+support", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform @ home, chat+support")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_anchor_and_home_expansion_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle, 04:46
        # run): a caret anchors a pattern and a
        # tilde anywhere expands or marks a
        # backup wherever identities join search
        # patterns, paths or command lines. The
        # free-text description keeps its
        # punctuation.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion^ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core~ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web^search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web~search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform ^ home ~ chat", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform ^ home ~ chat")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_trailing_separator_and_comment_marker_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): a trailing
        # separator joins an identity to an empty
        # final segment and a hash anywhere starts
        # a comment or fragment wherever identities
        # join paths, command lines or addresses.
        # Internal whitespace still folds and the
        # free-text description keeps its marks.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai_", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("chat-",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion#ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web#search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform # home - chat", ("web-search",)
        )
        self.assertEqual(valid.description, "Platform # home - chat")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_dash_impersonator_and_compatibility_identities(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): a
        # non-ASCII dash impersonates the
        # separator hyphen in listings while
        # comparing as a different identity, and
        # a compatibility character folds to a
        # separator wherever other tools
        # normalise identities. The ASCII hyphen,
        # accented letters and the free-text
        # description stay valid.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\u2013ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core\u2212ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web\u2014search",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\u2043ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core\u2e3aai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web\u2e3bsearch",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\uff1aai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web\uff0fsearch",))
        valid = ProjectSpec(
            "caf\u00e9-ai", "core_ai", "Platform \u2013 chat\uff1a beta", ("web-search",)
        )
        self.assertEqual(valid.name, "caf\u00e9-ai")
        self.assertEqual(valid.description, "Platform \u2013 chat\uff1a beta")
        self.assertEqual(valid.capabilities, ("web-search",))

    def test_project_specs_reject_underscore_impersonator_and_folded_repeats(self):
        from gravion_trainner.projects import ProjectSpec

        # Regression (5 Dec 2026 cycle): a
        # non-ASCII underscore impersonates the
        # separator underscore in listings while
        # comparing as a different identity, and a
        # fullwidth capability spelling repeats
        # the ASCII capability wherever other
        # tools normalise it. The ASCII underscore
        # and distinct capabilities stay valid.
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\uff3fai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion\u2017ai", "core_ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core\u203fai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web\uff3fsearch",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web\u2017search",))
        with self.assertRaises(ValueError):
            ProjectSpec(
                "gravion-ai",
                "core_ai",
                "Platform.",
                ("web search", "\uff57\uff45\uff42 search"),
            )
        valid = ProjectSpec(
            "gravion_ai", "core_ai", "Platform.", ("web_search", "chat")
        )
        self.assertEqual(valid.name, "gravion_ai")
        self.assertEqual(valid.capabilities, ("web_search", "chat"))

    def test_leading_underscore_and_repeated_separator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A leading underscore marks an identity
        # private and a repeated separator
        # impersonates the single-separator
        # spelling; internal single separators
        # stay valid.
        for bad_name in ("_gravion", "gravion--ai", "gravion__ai", "gravion-_ai"):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "_core", "Platform.", ("chat",))
        for bad_capability in ("_chat", "web--search", "web__search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform.", ("web-search", "chat_2")
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_dot_impersonator_and_unassigned_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A non-ASCII dot impersonates the dotted
        # spelling and an unassigned or private-use
        # character has no agreed rendering; an
        # internal ASCII dot stays valid.
        for bad_name in (
            "gravion\uFF0Eai",
            "gravion\u3002ai",
            "gravion\ue000ai",
            "gravion\u0378ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\uFF0Eai", "Platform.", ("chat",))
        for bad_capability in ("web\uFF0Esearch", "chat\ue000"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec("gravion.ai", "core", "Platform.", ("chat",))
        self.assertEqual(valid.name, "gravion.ai")

    def test_slash_impersonator_and_orphan_mark_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A slash-shaped symbol impersonates the
        # path separator and a combining mark with
        # no letter before it renders on a
        # placeholder; a mark riding on a letter
        # stays valid.
        for bad_name in (
            "gravion\u2044ai",
            "gravion\u2215ai",
            "gravion\u29f8ai",
            "\u0301gravion",
            "gravion-\u0301ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2044ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2215search", "\u0301chat"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec("cafe\u0301-ai", "core", "Platform.", ("chat",))
        self.assertEqual(valid.name, "caf\u00e9-ai")

    def test_colon_impersonator_and_dot_adjacent_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A colon-shaped modifier impersonates
        # the drive or stream separator and a
        # separator beside a dot names an empty
        # segment; a dot between letters and
        # single separators stay valid.
        for bad_name in (
            "gravion\u02f8ai",
            "gravion\ua789ai",
            "gravion-.ai",
            "gravion.-ai",
            "gravion_.ai",
            "gravion._ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u02d0ai", "Platform.", ("chat",))
        for bad_capability in ("web\u02f8search", "web-.search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec("gravion.ai", "core-ai", "Platform.", ("web.search",))
        self.assertEqual(valid.name, "gravion.ai")

    def test_pipe_and_tilde_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A pipe-shaped letter impersonates the
        # shell pipe separator and a tilde-shaped
        # modifier impersonates the home marker;
        # plain letters and single separators
        # stay valid.
        for bad_name in (
            "gravion\u01c0ai",
            "gravion\u2223ai",
            "gravion\u02c8ai",
            "gravion\u02dcai",
            "gravion\u223cai",
            "gravion\ufe4bai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u02ccai", "Platform.", ("chat",))
        for bad_capability in ("web\u01c0search", "web\u02dcsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec("gravion-ai", "core_ai", "Platform.", ("web.search",))
        self.assertEqual(valid.name, "gravion-ai")

    def test_quote_and_asterisk_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A typographic quote impersonates the
        # quote character that splits quoted fields
        # and an asterisk-shaped symbol impersonates
        # the glob wildcard; plain letters, single
        # separators and the free-text description
        # stay valid.
        for bad_name in (
            "gravion\u2019ai",
            "gravion\u201cai",
            "gravion\u02b9ai",
            "gravion\u2032ai",
            "gravion\u201aai",
            "gravion\u201eai",
            "gravion\u02bbai",
            "gravion\u02bcai",
            "gravion\uff02ai",
            "gravion\uff07ai",
            "gravion\u00abai",
            "gravion\u00bbai",
            "gravion\u05f3ai",
            "gravion\u05f4ai",
            "gravion\u201bai",
            "gravion\u201fai",
            "gravion\u275bai",
            "gravion\u275cai",
            "gravion\u275dai",
            "gravion\u275eai",
            "gravion\u275fai",
            "gravion\u2760ai",
            "gravion\u2e42ai",
            "gravion\u301dai",
            "gravion\u301eai",
            "gravion\u301fai",
            "gravion\u2217ai",
            "gravion\u204eai",
            "gravion\u2731ai",
            "gravion\uff0aai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u201dai", "Platform.", ("chat",))
        for bad_capability in (
            "web\u2019search",
            "web\u2217search",
            "web\uff0asearch",
            "web\u201asearch",
            "web\u02bbsearch",
            "web\uff02search",
            "web\u00absearch",
            "web\u201bsearch",
            "web\u275dsearch",
            "web\u301dsearch",
            "web\u05f3search",
        ):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u201cchat\u201d notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_bracket_brace_angle_parenthesis_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A parenthesis-, bracket-, brace- or angle-shaped
        # ornament reads as the grouping, expansion or
        # redirection character in listings yet compares
        # as a different identity, so it impersonates the
        # grouped, expanded or redirected spelling
        # instead of naming one project; plain letters,
        # single separators and the free-text description
        # stay valid. The fullwidth parentheses, brackets
        # and braces fail with their family reason, not
        # the compatibility-folded separator one, and the
        # modifier-letter arrowheads fail with the angle
        # reason, not the spacing-modifier one.
        for bad_name, pattern in (
            ("gravion\uff08ai", "parenthesis impersonator"),
            ("gravion\uff09ai", "parenthesis impersonator"),
            ("gravion\uff5fai", "parenthesis impersonator"),
            ("gravion\uff60ai", "parenthesis impersonator"),
            ("gravion\u2768ai", "parenthesis impersonator"),
            ("gravion\u2769ai", "parenthesis impersonator"),
            ("gravion\u27eeai", "parenthesis impersonator"),
            ("gravion\u27efai", "parenthesis impersonator"),
            ("gravion\u2985ai", "parenthesis impersonator"),
            ("gravion\u2986ai", "parenthesis impersonator"),
            ("gravion\u2e28ai", "parenthesis impersonator"),
            ("gravion\u2e29ai", "parenthesis impersonator"),
            ("gravion\uff3bai", "bracket impersonator"),
            ("gravion\uff3dai", "bracket impersonator"),
            ("gravion\u3010ai", "bracket impersonator"),
            ("gravion\u3011ai", "bracket impersonator"),
            ("gravion\u3014ai", "bracket impersonator"),
            ("gravion\u3015ai", "bracket impersonator"),
            ("gravion\u3016ai", "bracket impersonator"),
            ("gravion\u3017ai", "bracket impersonator"),
            ("gravion\u301aai", "bracket impersonator"),
            ("gravion\u301bai", "bracket impersonator"),
            ("gravion\u27e6ai", "bracket impersonator"),
            ("gravion\u27e7ai", "bracket impersonator"),
            ("gravion\u298bai", "bracket impersonator"),
            ("gravion\u298cai", "bracket impersonator"),
            ("gravion\u2772ai", "bracket impersonator"),
            ("gravion\u2773ai", "bracket impersonator"),
            ("gravion\u2e26ai", "bracket impersonator"),
            ("gravion\u2e27ai", "bracket impersonator"),
            ("gravion\uff5bai", "brace impersonator"),
            ("gravion\uff5dai", "brace impersonator"),
            ("gravion\u2983ai", "brace impersonator"),
            ("gravion\u2984ai", "brace impersonator"),
            ("gravion\u2774ai", "brace impersonator"),
            ("gravion\u2775ai", "brace impersonator"),
            ("gravion\u3008ai", "angle impersonator"),
            ("gravion\u3009ai", "angle impersonator"),
            ("gravion\u300aai", "angle impersonator"),
            ("gravion\u300bai", "angle impersonator"),
            ("gravion\u27e8ai", "angle impersonator"),
            ("gravion\u27e9ai", "angle impersonator"),
            ("gravion\u29fcai", "angle impersonator"),
            ("gravion\u29fdai", "angle impersonator"),
            ("gravion\u2039ai", "angle impersonator"),
            ("gravion\u203aai", "angle impersonator"),
            ("gravion\u02c2ai", "angle impersonator"),
            ("gravion\u02c3ai", "angle impersonator"),
            ("gravion\u276eai", "angle impersonator"),
            ("gravion\u276fai", "angle impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaisesRegex(ValueError, "parenthesis impersonator"):
            ProjectSpec("gravion", "core\uff08ai", "Platform.", ("chat",))
        for bad_capability, pattern in (
            ("web\uff08search", "parenthesis impersonator"),
            ("web\u3008search", "angle impersonator"),
            ("web\u3010search", "bracket impersonator"),
            ("web\uff5bsearch", "brace impersonator"),
            ("web\u2983search", "brace impersonator"),
            ("web\u02c2search", "angle impersonator"),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform (chat) [notes] {v1} notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_equals_and_percent_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An equals-shaped symbol impersonates
        # the assignment separator and a
        # percent-shaped symbol impersonates the
        # format marker; plain letters, single
        # separators and the free-text description
        # stay valid.
        for bad_name in (
            "gravion\u2248ai",
            "gravion\u2261ai",
            "gravion\u2550ai",
            "gravion\u066aai",
            "gravion\u2030ai",
            "gravion\u2031ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2030ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2261search", "web\u2030search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u2248 chat \u2030 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_caret_and_angle_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A caret-shaped symbol impersonates the
        # pattern anchor and an angle-shaped symbol
        # impersonates the redirection brackets;
        # plain letters, single separators and the
        # free-text description stay valid.
        for bad_name in (
            "gravion\u02c4ai",
            "gravion\u02c6ai",
            "gravion\u2038ai",
            "gravion\u2303ai",
            "gravion\u2039ai",
            "gravion\u203aai",
            "gravion\u02c2ai",
            "gravion\u02c3ai",
            "gravion\u276eai",
            "gravion\u276fai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2038ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2039ai", "Platform.", ("chat",))
        for bad_capability in ("web\u02c6search", "web\u203asearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u2038 chat \u2039 notes \u203a.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_repeated_dot_and_semicolon_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A repeated dot names an empty segment
        # between the dots and a semicolon-shaped
        # symbol impersonates the shell command
        # separator; a single dot between letters
        # and the free-text description stay valid.
        for bad_name in (
            "gravion..ai",
            "gravion...ai",
            "gravion\u061bai",
            "gravion\u1364ai",
            "gravion\u204fai",
            "gravion\u236eai",
            "gravion\u2e35ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core..ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u204fai", "Platform.", ("chat",))
        for bad_capability in ("web..search", "web\u061bsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion.ai", "core_ai", "Platform .. chat \u204f notes.", ("web.search",)
        )
        self.assertEqual(valid.name, "gravion.ai")

    def test_comma_and_question_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A comma-shaped symbol impersonates
        # the list separator and a
        # question-shaped symbol impersonates
        # the glob wildcard; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u060cai",
            "gravion\u066cai",
            "gravion\u2e41ai",
            "gravion\u3001ai",
            "gravion\u00bfai",
            "gravion\u061fai",
            "gravion\u2e2eai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u3001ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u061fai", "Platform.", ("chat",))
        for bad_capability in ("web\u060csearch", "web\u00bfsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u060c chat \u061f notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_exclamation_and_ampersand_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An exclamation-shaped symbol impersonates
        # the shell history expansion mark and an
        # ampersand-shaped symbol impersonates the
        # shell background separator; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u01c3ai",
            "gravion\u1944ai",
            "gravion\u2e51ai",
            "gravion\u2e53ai",
            "gravion\u214bai",
            "gravion\u204aai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u01c3ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u214bai", "Platform.", ("chat",))
        for bad_capability in ("web\u01c3search", "web\u204asearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u01c3 chat \u214b notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_hash_and_parenthesis_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A hash-shaped symbol impersonates
        # the comment marker and a
        # parenthesis-shaped ornament
        # impersonates the shell grouping
        # character; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u266fai",
            "gravion\u2317ai",
            "gravion\u2768ai",
            "gravion\u2769ai",
            "gravion\u27eeai",
            "gravion\u27efai",
            "gravion\u2985ai",
            "gravion\u2986ai",
            "gravion\u2e28ai",
            "gravion\u2e29ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u266fai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2768ai", "Platform.", ("chat",))
        for bad_capability in ("web\u266fsearch", "web\u2769search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u266f chat \u2768 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_bracket_and_brace_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A bracket-shaped ornament impersonates
        # the shell grouping character and a
        # brace-shaped ornament impersonates the
        # shell expansion character; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u2772ai",
            "gravion\u2773ai",
            "gravion\u27e6ai",
            "gravion\u27e7ai",
            "gravion\u298bai",
            "gravion\u298cai",
            "gravion\u2e26ai",
            "gravion\u2e27ai",
            "gravion\u301aai",
            "gravion\u301bai",
            "gravion\u2774ai",
            "gravion\u2775ai",
            "gravion\u2983ai",
            "gravion\u2984ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2772ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2774ai", "Platform.", ("chat",))
        for bad_capability in ("web\u27e7search", "web\u2984search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u2772 chat \u2774 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_backslash_and_plus_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A backslash-shaped symbol impersonates
        # the shell escape character and a
        # plus-shaped symbol impersonates the
        # joining mark; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u29f5ai",
            "gravion\u2572ai",
            "gravion\u2795ai",
            "gravion\u271aai",
            "gravion\u271bai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u29f5ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2795ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2572search", "web\u271bsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u29f5 chat \u2795 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_cross_and_division_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A cross-shaped symbol impersonates
        # the letter x joining mark and a
        # division-shaped symbol impersonates
        # the slash separator; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u2715ai",
            "gravion\u2716ai",
            "gravion\u00d7ai",
            "gravion\u2a2fai",
            "gravion\u00f7ai",
            "gravion\u27ccai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2715ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u00f7ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2716search", "web\u27ccsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u2715 chat \u00f7 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_backtick_and_bullet_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A grave-shaped modifier impersonates
        # the shell substitution backtick and a
        # bullet-shaped symbol impersonates the
        # dot separator; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u02cbai",
            "gravion\u02ceai",
            "gravion\u02f4ai",
            "gravion\u02f5ai",
            "gravion\u2035ai",
            "gravion\u00b7ai",
            "gravion\u2022ai",
            "gravion\u2027ai",
            "gravion\u22c5ai",
            "gravion\u30fbai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u02cbai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2022ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2035search", "web\u22c5search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u02cb chat \u2022 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_ellipsis_and_star_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An ellipsis-shaped symbol impersonates
        # the repeated dot separator and a
        # star-shaped symbol impersonates the
        # asterisk glob wildcard; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u2025ai",
            "gravion\u2026ai",
            "gravion\u22efai",
            "gravion\u2605ai",
            "gravion\u2606ai",
            "gravion\u2726ai",
            "gravion\u2727ai",
            "gravion\u2732ai",
            "gravion\u2733ai",
            "gravion\u2734ai",
            "gravion\u2735ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2026ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2605ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2026search", "web\u2733search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u2026 chat \u2605 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_check_and_arrow_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A check-shaped symbol impersonates a
        # status verdict and an arrow-shaped
        # symbol impersonates a flow marker;
        # the free-text description keeps both
        # spellings.
        for bad_name in (
            "gravion\u2610ai",
            "gravion\u2611ai",
            "gravion\u2612ai",
            "gravion\u2713ai",
            "gravion\u2714ai",
            "gravion\u2717ai",
            "gravion\u2718ai",
            "gravion\u2190ai",
            "gravion\u2191ai",
            "gravion\u2192ai",
            "gravion\u2193ai",
            "gravion\u21d0ai",
            "gravion\u21d2ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2713ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2192ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2714search", "web\u21d2search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u2713 chat \u2192 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_geometric_and_heart_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A geometric shape impersonates a
        # decorative badge and a heart-shaped
        # symbol impersonates an endorsement
        # marker; the free-text description
        # keeps both spellings.
        for bad_name in (
            "gravion\u25a0ai",
            "gravion\u25b2ai",
            "gravion\u25cfai",
            "gravion\u25c6ai",
            "gravion\u2661ai",
            "gravion\u2665ai",
            "gravion\u2764ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u25cfai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2665ai", "Platform.", ("chat",))
        for bad_capability in ("web\u25a0search", "web\u2764search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u25cf chat \u2665 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_rupee_sign_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # The rupee sign folds to the plain
        # letters Rs with no separator, so it
        # impersonates the letter spelling in
        # identity fields and capabilities;
        # the free-text description keeps it.
        with self.assertRaisesRegex(ValueError, "currency"):
            ProjectSpec("gravion\u20a8ai", "core", "Platform.", ("chat",))
        with self.assertRaisesRegex(ValueError, "currency"):
            ProjectSpec("gravion", "core\u20a8ai", "Platform.", ("chat",))
        with self.assertRaisesRegex(ValueError, "currency"):
            ProjectSpec("gravion", "core", "Platform.", ("web\u20a8search",))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u20a8 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_currency_and_at_sign_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A fullwidth or small currency sign
        # impersonates the ASCII sign and a
        # fullwidth or small at sign
        # impersonates the ASCII at sign; the
        # free-text description keeps both
        # spellings.
        for bad_name in (
            "gravion\uff04ai",
            "gravion\ufe69ai",
            "gravion\uffe0ai",
            "gravion\uffe1ai",
            "gravion\uffe5ai",
            "gravion\uff20ai",
            "gravion\ufe6bai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\uff04ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\uff20ai", "Platform.", ("chat",))
        for bad_capability in ("web\uff04search", "web\ufe6bsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \uff04 chat \uff20 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_enclosed_and_fullwidth_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An enclosed letter or digit
        # impersonates the plain letter or
        # digit and a fullwidth letter or
        # digit impersonates the ASCII
        # spelling; the free-text
        # description keeps both spellings.
        for bad_name in (
            "gravion\u24b6ai",
            "gravion\u24d0ai",
            "gravion\u2460ai",
            "\uff47ravion-ai",
            "gravion-\uff21i",
            "gravion\uff11ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u24b6ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\uff47ai", "Platform.", ("chat",))
        for bad_capability in ("web\u24b6search", "web\uff47search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai", "core_ai", "Platform \u24b6 chat \uff47 notes.", ("chat",)
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_mathematical_and_superscript_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A mathematical alphanumeric
        # letter or digit impersonates
        # the plain spelling and a
        # superscript or subscript letter
        # or digit impersonates the
        # plain spelling; the free-text
        # description keeps both
        # spellings.
        for bad_name in (
            "\U0001d420ravion-ai",
            "gravion-\U0001d400i",
            "gravion\U0001d7cfai",
            "\U0001d4c1ravion-ai",
            "gravion\u00b2ai",
            "gravion\u2081ai",
            "gravion\u1d43i",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001d420ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u00b2ai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001d420search", "web\u00b2search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai",
            "core_ai",
            "Platform \U0001d420 chat \u00b2 notes.",
            ("chat",),
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_roman_numeral_and_fraction_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Roman numeral impersonates
        # the plain letters of the
        # numeral and a vulgar fraction
        # impersonates the plain
        # digit-and-slash spelling; the
        # free-text description keeps
        # both spellings.
        for bad_name in (
            "gravion-\u216b",
            "gravion-\u2173",
            "\u2160ravion-ai",
            "gravion-\u00bd",
            "gravion-\u215c",
            "\u00bcravion-ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u216bai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u00bdai", "Platform.", ("chat",))
        for bad_capability in ("web\u216bsearch", "web\u00bdsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai",
            "core_ai",
            "Platform \u216b chat \u00bd notes.",
            ("chat",),
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_letterlike_and_squared_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A letterlike symbol impersonates
        # the plain letter or letters it
        # stands for and a squared letter
        # impersonates the plain letter;
        # the free-text description keeps
        # both spellings.
        for bad_name in (
            "gravion\u2102ai",
            "\u2113ravion-ai",
            "gravion-\u2116",
            "gravion\U0001f130ai",
            "\U0001f131ravion-ai",
            "gravion-\U0001f149",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2102ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f130ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2102search", "web\U0001f130search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai",
            "core_ai",
            "Platform \u2102 chat \U0001f130 notes.",
            ("chat",),
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_negative_circled_and_squared_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A negative circled or negative squared
        # letter reads as the plain letter in
        # listings yet compares as a different
        # identity; the free-text description
        # keeps both spellings.
        for bad_name in (
            "gravion\U0001f150ai",
            "\U0001f169ravion-ai",
            "gravion-\U0001f170",
            "gravion\U0001f189ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f150ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f170ai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001f150search", "web\U0001f170search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-ai",
            "core_ai",
            "Platform \U0001f150 chat \U0001f170 notes.",
            ("chat",),
        )
        self.assertEqual(valid.name, "gravion-ai")

    def test_dingbat_circled_and_regional_indicator_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A dingbat circled digit or regional
        # indicator letter reads as the plain
        # digit or letter in listings yet compares
        # as a different identity; plain digits and
        # letters and the free-text description
        # keep both spellings.
        for bad_name in (
            "gravion\u2776ai",
            "\u2793ravion-ai",
            "gravion-\u2780",
            "gravion\U0001f1e6ai",
            "\U0001f1ffravion-ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2776ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f1e6ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2776search", "web\U0001f1e6search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u2776 chat \U0001f1e6 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_enclosing_mark_and_non_ascii_digit_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A combining enclosing mark wraps the
        # letter or digit before it in a circle,
        # square or keycap, and a non-ASCII decimal
        # digit reads as the plain digit, yet both
        # compare as a different identity; plain
        # digits, an accent riding on a letter and
        # the free-text description keep both
        # spellings.
        for bad_name in (
            "gravionA\u20ddai",
            "gravionA\u20deai",
            "gravion2\u20e3ai",
            "gravion\u0662ai",
            "\u0968ravion-ai",
            "gravion-\u0e52",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "coreA\u20ddai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u0662ai", "Platform.", ("chat",))
        for bad_capability in ("webA\u20ddsearch", "web\u0662search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "cafe\u0301-2ai",
            "core_ai",
            "Platform A\u20dd chat \u0662 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "caf\u00e9-2ai")

    def test_small_capital_and_segmented_digit_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A small-capital modifier letter reads
        # as the plain capital and a segmented
        # digit reads as the plain digit, yet
        # both compare as a different identity;
        # plain letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\u1d07ai",
            "\u1d00ravion-ai",
            "gravion-\u1d0f",
            "gravion\U0001fbf2ai",
            "\U0001fbf8ravion-ai",
            "gravion-\U0001fbf0",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u1d07ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001fbf2ai", "Platform.", ("chat",))
        for bad_capability in ("web\u1d07search", "web\U0001fbf2search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u1d07 chat \U0001fbf2 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_enclosed_supplement_digit_and_phonetic_extension_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An enclosed supplement digit reads
        # as the plain digit and a phonetic
        # extension letter reads as the plain
        # letter, yet both compare as a
        # different identity; plain letters
        # and digits and the free-text
        # description keep both spellings.
        for bad_name in (
            "gravion\U0001f100ai",
            "\U0001f109ravion-ai",
            "gravion-\U0001f10a",
            "gravion\u1d6bai",
            "\u1d77ravion-ai",
            "gravion-\u1d7f",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f100ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u1d6bai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001f100search", "web\u1d6bsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \U0001f100 chat \u1d6b notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_enclosed_supplement_zero_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A circled zero variant reads as
        # the plain digit zero, yet
        # compares as a different identity;
        # plain letters and digits and the
        # free-text description keep the
        # spelling.
        for bad_name in (
            "gravion\U0001f10bai",
            "\U0001f10cravion-ai",
            "gravion-\U0001f10d",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f10bai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001f10bsearch", "web\U0001f10dsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \U0001f10b chat notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_enclosed_supplement_letter_and_phonetic_supplement_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An enclosed supplement letter reads
        # as the plain letter and a phonetic
        # extension supplement letter reads
        # as the plain letter, yet both
        # compare as a different identity;
        # plain letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\U0001f12aai",
            "\U0001f12bravion-ai",
            "gravion-\U0001f12e",
            "gravion\u1d80ai",
            "\u1d8aravion-ai",
            "gravion-\u1d9f",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f12aai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u1d80ai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001f12asearch", "web\u1d80search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \U0001f12a chat \u1d80 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_squared_abbreviation_and_modifier_supplement_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A squared abbreviation reads as
        # the plain letters it stands for
        # and a modifier letter supplement
        # letter reads as the plain letter,
        # yet both compare as a different
        # identity; plain letters and digits
        # and the free-text description keep
        # both spellings.
        for bad_name in (
            "gravion\U0001f14aai",
            "\U0001f14dravion-ai",
            "gravion-\U0001f14f",
            "gravion\u1da0ai",
            "\u1dabravion-ai",
            "gravion-\u1dbf",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f14aai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u1da0ai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001f14asearch", "web\u1da0search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \U0001f14a chat \u1da0 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_negative_squared_abbreviation_and_squared_word_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A negative squared abbreviation
        # reads as the plain letters it
        # stands for and a squared word
        # reads as the plain letters it
        # stands for, yet both compare as
        # a different identity; plain
        # letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\U0001f18aai",
            "\U0001f18eravion-ai",
            "gravion-\U0001f18f",
            "gravion\U0001f190ai",
            "\U0001f198ravion-ai",
            "gravion-\U0001f1ac",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f18aai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001f190ai", "Platform.", ("chat",))
        for bad_capability in ("web\U0001f18asearch", "web\U0001f190search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \U0001f18a chat \U0001f190 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_spacing_modifier_and_modifier_tone_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A spacing modifier letter reads
        # as the plain letter it modifies
        # and a modifier tone letter reads
        # as a plain letter or mark, yet
        # both compare as a different
        # identity; plain letters and
        # digits and the free-text
        # description keep both spellings.
        for bad_name in (
            "gravion\u02b0ai",
            "\u02e0ravion-ai",
            "gravion-\u02ec",
            "gravion\ua700ai",
            "\ua708ravion-ai",
            "gravion-\ua71b",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u02b0ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ua700ai", "Platform.", ("chat",))
        for bad_capability in ("web\u02b0search", "web\ua700search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u02b0 chat \ua700 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_ipa_extension_and_ligature_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An IPA extension letter reads as
        # the plain letter and a Latin
        # ligature reads as the plain
        # letters it joins, yet both
        # compare as a different identity;
        # plain letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\u0251ai",
            "\u0261ravion-ai",
            "gravion-\u0274",
            "gravion\ufb01ai",
            "\ufb00ravion-ai",
            "gravion-\ufb06",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u0251ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufb01ai", "Platform.", ("chat",))
        for bad_capability in ("web\u0251search", "web\ufb01search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u0251 chat \ufb01 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_latin_extended_e_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Latin Extended-E small letter
        # reads as the plain letter, yet
        # compares as a different identity;
        # plain letters and digits and the
        # free-text description keep the
        # spelling.
        for bad_name in (
            "gravion\uab53ai",
            "\uab30ravion-ai",
            "gravion-\uab5a",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\uab53ai", "Platform.", ("chat",))
        for bad_capability in ("web\uab53search", "web\uab30search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \uab53 chat notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_latin_extended_c_and_d_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Latin Extended-C letter and a
        # Latin Extended-D letter each read
        # as the plain letter, yet compare
        # as a different identity; plain
        # letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\u2c63ai",
            "\u2c60ravion-ai",
            "gravion-\u2c7c",
            "gravion\ua730ai",
            "\ua720ravion-ai",
            "gravion-\ua7f8",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2c63ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ua730ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2c63search", "web\ua730search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u2c63 chat \ua730 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_latin_extended_f_and_g_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Latin Extended-F modifier
        # letter and a Latin Extended-G
        # letter each read as the plain
        # letter, yet compare as a
        # different identity; plain
        # letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\U00010783ai",
            "\U00010780ravion-ai",
            "gravion-\U000107ba",
            "gravion\U0001df02ai",
            "\U0001df00ravion-ai",
            "gravion-\U0001df2a",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U00010783ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\U0001df02ai", "Platform.", ("chat",))
        for bad_capability in ("web\U00010783search", "web\U0001df02search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \U00010783 chat \U0001df02 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_latin_extended_a_and_b_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Latin Extended-A letter and a
        # Latin Extended-B letter each read
        # as the plain letter, yet compare
        # as a different identity; plain
        # letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\u0101ai",
            "\u0100ravion-ai",
            "gravion-\u015f",
            "gravion\u0192ai",
            "\u0180ravion-ai",
            "gravion-\u024f",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u0101ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u0192ai", "Platform.", ("chat",))
        for bad_capability in ("web\u0101search", "web\u0192search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u0101 chat \u0192 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_latin_extended_additional_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Latin Extended Additional letter
        # reads as the plain letter, yet
        # compares as a different identity;
        # plain letters and digits and the
        # free-text description keep the
        # spelling.
        for bad_name in (
            "gravion\u1e09ai",
            "\u1e00ravion-ai",
            "gravion-\u1ea0",
            "gravion\u1e9eai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u1e09ai", "Platform.", ("chat",))
        for bad_capability in ("web\u1e09search", "web\u1ea0search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u1e09 chat notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_presentation_form_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An alphabetic presentation form
        # reads as the plain letters it
        # stands for, yet compares as a
        # different identity; plain letters
        # and digits and the free-text
        # description keep the spelling.
        for bad_name in (
            "gravion\ufb13ai",
            "\ufb17ravion-ai",
            "gravion-\ufb14",
            "gravion\ufb4fai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufb13ai", "Platform.", ("chat",))
        for bad_capability in ("web\ufb13search", "web\ufb4fsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \ufb13 chat notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_arabic_presentation_form_impersonator_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An Arabic presentation form reads
        # as the plain Arabic letter it
        # stands for, yet compares as a
        # different identity; plain letters
        # and digits and the free-text
        # description keep the spelling.
        for bad_name in (
            "gravion\ufb50ai",
            "\ufb56ravion-ai",
            "gravion-\ufe8d",
            "gravion\ufef3ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufb50ai", "Platform.", ("chat",))
        for bad_capability in ("web\ufb50search", "web\ufe8dsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \ufb50 chat \ufe8d notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_squared_latin_abbreviation_and_vertical_presentation_form_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A squared Latin abbreviation reads
        # as the plain letters it stands for
        # and a vertical presentation form
        # reads as the separator it stands
        # for, yet both compare as a
        # different identity; plain letters
        # and digits and the free-text
        # description keep both spellings.
        for bad_name in (
            "gravion\u338fai",
            "\u3371ravion-ai",
            "gravion-\u33ff",
            "gravion\ufe11ai",
            "\ufe12ravion-ai",
            "gravion-\ufe19",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u338fai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufe17ai", "Platform.", ("chat",))
        for bad_capability in ("web\u338fsearch", "web\ufe19search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u338f chat \ufe19 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_enclosed_cjk_and_cjk_vertical_form_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # An enclosed CJK character reads as
        # the circled number it stands for
        # and a CJK vertical form reads as
        # the punctuation it stands for, yet
        # both compare as a different
        # identity; plain letters and digits
        # and the free-text description keep
        # both spellings.
        for bad_name in (
            "gravion\u32d1ai",
            "\u32d1ravion-ai",
            "gravion-\u32d1",
            "gravion\ufe45ai",
            "\ufe49ravion-ai",
            "gravion-\ufe49",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u32d1ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufe45ai", "Platform.", ("chat",))
        for bad_capability in ("web\u32d1search", "web\ufe49search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u32d1 chat \ufe49 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_cjk_radical_and_kangxi_radical_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A CJK radical supplement character
        # and a Kangxi radical read as the
        # ideograph they stand for, yet both
        # compare as a different identity;
        # plain letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\u2e80ai",
            "\u2e80ravion-ai",
            "gravion-\u2e80",
            "gravion\u2f00ai",
            "\u2f00ravion-ai",
            "gravion-\u2f00",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2e80ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u2f00ai", "Platform.", ("chat",))
        for bad_capability in ("web\u2e80search", "web\u2f00search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u2e80 chat \u2f00 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_halfwidth_katakana_and_small_form_variant_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A halfwidth Katakana form and a
        # small form variant read as the
        # Katakana syllable or punctuation
        # they stand for, yet both compare
        # as a different identity; plain
        # letters and digits and the
        # free-text description keep both
        # spellings.
        for bad_name in (
            "gravion\uff76ai",
            "\uff76ravion-ai",
            "gravion-\uff9d",
            "gravion\ufe50ai",
            "\ufe50ravion-ai",
            "gravion-\ufe52",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\uff76ai", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufe50ai", "Platform.", ("chat",))
        for bad_capability in ("web\uff76search", "web\ufe50search"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \uff76 chat \ufe50 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")

    def test_cyrillic_and_greek_lookalike_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A Cyrillic lookalike letter and a
        # Greek lookalike letter read as the
        # Latin letter they resemble, yet both
        # compare as a different identity;
        # plain letters and digits and the
        # free-text description keep both
        # spellings, and non-lookalike
        # Cyrillic and Greek letters stay
        # valid in identities.
        for bad_name in (
            "gr\u0430vion-ai",
            "gravion-\u0430i",
            "gr\u0435vion-ai",
            "gravi\u043en-ai",
            "gravion-\u0440",
            "gr\u03b1vion-ai",
            "gravion-\u03bf",
            "gr\u03b5vion-ai",
            "gravi\u03c1n-ai",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u0430i", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\u03b1i", "Platform.", ("chat",))
        for bad_capability in ("web\u0430search", "web\u03bfsearch"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "gravion-2ai",
            "core_ai",
            "Platform \u0430 chat \u03b1 notes.",
            ("chat2",),
        )
        self.assertEqual(valid.name, "gravion-2ai")
        non_lookalike = ProjectSpec(
            "gravion-\u0436\u0444",
            "core_\u03b4\u03b8",
            "Platform.",
            ("chat",),
        )
        self.assertEqual(non_lookalike.name, "gravion-\u0436\u0444")

    def test_blank_rendering_identities_rejected(self):
        from gravion_trainner.projects import ProjectSpec

        # A variation selector, grapheme joiner or
        # filler letter renders as nothing yet
        # compares as a different identity, and a
        # filler alone names nothing while passing
        # as a letter; an accent riding on a letter
        # and the free-text description stay valid.
        for bad_name in (
            "gravion\ufe0fai",
            "gravion\u034fai",
            "gravion\u3164ai",
            "gravion\u2800ai",
            "gravion\U000e0100ai",
            "gravion\u180fai",
            "\u3164",
        ):
            with self.assertRaises(ValueError, msg=bad_name):
                ProjectSpec(bad_name, "core", "Platform.", ("chat",))
        with self.assertRaises(ValueError):
            ProjectSpec("gravion", "core\ufe0fai", "Platform.", ("chat",))
        for bad_capability in ("chat\ufe0f", "web\u2800search", "\u3164"):
            with self.assertRaises(ValueError, msg=bad_capability):
                ProjectSpec("gravion", "core", "Platform.", (bad_capability,))
        valid = ProjectSpec(
            "cafe\u0301-ai", "core", "Platform \u2764\ufe0f chat", ("chat",)
        )
        self.assertEqual(valid.name, "caf\u00e9-ai")
        self.assertEqual(valid.description, "Platform \u2764\ufe0f chat")

    def test_project_identities_reject_backslash_impostor(self):
        from gravion_trainner.projects import ProjectSpec

        # The set minus U+2216 reads as the path
        # separator in listings yet compares as a
        # different identity, and it never folds to
        # the ASCII backslash, so the path and
        # compatibility checks never saw it in the
        # name, role or capabilities.
        for kwargs in (
            {"name": "gravion\u2216ai"},
            {"role": "core\u2216ai"},
            {"capabilities": ("cha\u2216t",)},
        ):
            fields = {
                "name": "gravion-ai",
                "role": "core_ai",
                "description": "Platform.",
                "capabilities": ("chat",),
            }
            fields.update(kwargs)
            with self.assertRaisesRegex(
                ValueError, "backslash impersonator", msg=str(kwargs)
            ):
                ProjectSpec(**fields)

    def test_project_identities_reject_remaining_separator_impostors(self):
        from gravion_trainner.projects import ProjectSpec

        # Colon, pipe, tilde, comma, question,
        # exclamation, plus and cross spellings the
        # evaluator identities already rejected were
        # still accepted as project name, role and
        # capability spellings, filing one project
        # under a name nobody can match to the
        # stated one.
        impostors = (
            "\u0589\u2236"  # colon
            "\u2016\u23b8\u2758"  # pipe
            "\u223d"  # tilde
            "\u2e32\u2e34\uff64"  # comma
            "\u203d"  # question
            "\u00a1"  # exclamation
            "\u229e"  # plus
            "\u2629\u271c"  # cross
        )
        for char in impostors:
            for kwargs in (
                {"name": f"gravion{char}ai"},
                {"role": f"core{char}ai"},
                {"capabilities": (f"cha{char}t",)},
            ):
                fields = {
                    "name": "gravion-ai",
                    "role": "core_ai",
                    "description": "Platform.",
                    "capabilities": ("chat",),
                }
                fields.update(kwargs)
                with self.assertRaisesRegex(
                    ValueError, "impersonator", msg=repr(kwargs)
                ):
                    ProjectSpec(**fields)
        valid = ProjectSpec(
            "gravion ai 2.0", "core_ai", "Platform.", ("web search",)
        )
        self.assertEqual(valid.name, "gravion ai 2.0")


class GravionTrainnerCliTests(unittest.TestCase):
    def test_json_reports_reject_non_finite_numbers(self):
        from gravion_trainner.cli import _write_json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                _write_json(str(Path(tmp) / "report.json"), {"score": float("nan")})

    def test_failed_report_write_keeps_previous_report(self):
        from gravion_trainner.cli import _write_json
        import tempfile

        # A payload that cannot be encoded as UTF-8
        # must fail without truncating the previous
        # verified report or leaving a temp file.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.json"
            _write_json(str(target), {"score": 1})
            before = target.read_text(encoding="utf-8")
            with self.assertRaises(ValueError):
                _write_json(str(target), {"note": "bad\ud800text"})
            self.assertEqual(target.read_text(encoding="utf-8"), before)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["report.json"])

    def test_test_all_script_calls_python3_not_bare_python(self):
        # The gate script runs the suite, the CLI help,
        # the compile check and the syntax and secret
        # scans: every interpreter call in it must name
        # python3, because a bare `python` names no
        # interpreter on systems without that alias and
        # the gate then fails before running any check.
        # The smoke commands are exempt: syntax-checks
        # rewrites their bare `python` to the running
        # interpreter itself.
        import re

        root = Path(__file__).parents[1]
        script = (root / "scripts" / "test-all.sh").read_text(encoding="utf-8")
        commands = "\n".join(
            line
            for line in script.splitlines()
            if not line.strip().startswith("#")
        )
        bare = re.findall(r"(?<![\w])python(?!3\b)", commands)
        self.assertEqual(bare, [])
        self.assertIn("python3 -m unittest", script)
        self.assertIn("python3 scripts/syntax-checks.py", script)
        self.assertIn("python3 scripts/scan-secrets.py", script)

    def test_docs_call_python3_not_bare_python(self):
        # The install, test and CLI commands in the
        # docs must name python3, because a bare
        # `python` names no interpreter on systems
        # without that alias and a copied command then
        # fails before running anything. Check labels
        # such as `python-compile` stay out of the
        # verdict: only a bare `python` command counts.
        import re

        root = Path(__file__).parents[1]
        files = [root / "README.md", root / "CONTRIBUTING.md"]
        files.extend(sorted((root / "docs").glob("*.md")))
        bare = []
        for path in files:
            text = path.read_text(encoding="utf-8")
            bare.extend(
                f"{path.name}:{match}"
                for match in re.findall(r"(?<![\w])python(?![\w-])", text)
            )
        self.assertEqual(bare, [])

    def test_the_command_can_be_called_with_an_argument_list(self):
        from gravion_trainner.cli import main
        import inspect
        signature = inspect.signature(main)
        self.assertIn("argv", signature.parameters)
        self.assertIsNone(signature.parameters["argv"].default)


class GravionTrainnerProjectImpostorRegressionTests(unittest.TestCase):
    def test_project_identities_reject_ordinal_and_raised_signs(self):
        from gravion_trainner.projects import ProjectSpec

        # Ordinal indicators and raised MC/MD/MR
        # signs read as plain letters in listings yet
        # compare as different identities, as the
        # accuracy labels already reject both
        # families; plain spaces and underscores
        # stay valid.
        for char, pattern in (
            ("\u00aa", "ordinal indicator impersonator"),
            ("\u00ba", "ordinal indicator impersonator"),
            ("\U0001f16a", "raised sign impersonator"),
            ("\U0001f16b", "raised sign impersonator"),
            ("\U0001f16c", "raised sign impersonator"),
        ):
            for kwargs in (
                {"name": f"gravion{char}ai", "role": "chat", "capabilities": ("chat",)},
                {"name": "gravion", "role": f"cha{char}t", "capabilities": ("chat",)},
                {"name": "gravion", "role": "chat", "capabilities": (f"cha{char}t",)},
            ):
                with self.assertRaisesRegex(ValueError, pattern):
                    ProjectSpec(description="Platform.", **kwargs)
        clean = ProjectSpec(
            name="gravion ai",
            role="chat_support",
            description="Platform.",
            capabilities=("chat support",),
        )
        self.assertEqual(clean.name, "gravion ai")


class GravionTrainnerNonPathArgumentRegressionTests(unittest.TestCase):
    def test_loaders_name_non_path_arguments_with_their_own_verdict(self):
        # A non-path argument (an int, None, bytes, or a
        # path-like resolving to bytes) leaked a raw
        # TypeError from Path() in every loader and
        # counter, past the ValueError handlers callers
        # already wrap them in; each now fails with its
        # own documented verdict, while a real string or
        # Path argument still loads.
        import json
        import os
        import tempfile

        from gravion_trainner.parameters import count_parameters_in_json_file

        class BytesPath(os.PathLike):
            def __fspath__(self):
                return b"weights.json"

        verdicts = (
            (gravion_trainner.load_dataset, ValueError, "Dataset path"),
            (gravion_trainner.load_mistakes, ValueError, "Mistake log path"),
            (
                gravion_trainner.count_catalog_parameters,
                ValueError,
                "Catalog path",
            ),
            (
                gravion_trainner.count_parameters_in_npz_file,
                ValueError,
                "Weights path",
            ),
            (count_parameters_in_json_file, ValueError, "Weights path"),
            (
                gravion_trainner.load_private_documents,
                gravion_trainner.PrivateDataError,
                "Private data source",
            ),
            (
                gravion_trainner.load_gravion_responder,
                gravion_trainner.GravionLocalError,
                "weights path",
            ),
        )
        for loader, error, pattern in verdicts:
            for bad in (123, None, b"weights.json", BytesPath()):
                with self.assertRaisesRegex(error, pattern):
                    loader(bad)
        with self.assertRaisesRegex(ValueError, "Weights path"):
            gravion_trainner.count_parameters_in_paths([BytesPath()])

        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cases.jsonl"
            dataset.write_text(
                json.dumps(
                    {
                        "id": "c1",
                        "prompt": "hi there",
                        "expected_contains": ["hi"],
                        "intent": "support",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(len(gravion_trainner.load_dataset(str(dataset))), 1)
            self.assertEqual(len(gravion_trainner.load_dataset(dataset)), 1)

    def test_cli_names_non_string_argv_instead_of_crashing(self):
        # A bare string argv was parsed character by
        # character (an invalid-choice error about its
        # first letter) and a non-string argument crashed
        # the parser with a raw TypeError; both are caller
        # errors the command now names itself with exit
        # code 2, while a list or tuple of strings runs.
        import contextlib
        import io

        from gravion_trainner.cli import main

        for bad in ("projects", [123], 123, b"projects"):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(main(bad), 2, bad)
            self.assertIn("argv must be a list of strings", stderr.getvalue())
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(("projects",)), 0)
        self.assertIn("gravion-ai", stdout.getvalue())


class GravionTrainnerUnencodablePathAndOversizedIntRegressionTests(
    unittest.TestCase
):
    def test_weights_and_catalog_paths_refuse_unencodable_spellings(self):
        # Regression: a weights or catalog path carrying
        # a null byte or a lone surrogate outside the
        # surrogateescape range leaked a raw embedded-null
        # or codec error (or a verdict quoting a path no
        # report write could encode) instead of its own
        # verdict, while a real non-UTF-8 file name and a
        # clean missing path still count or report.
        import os
        import tempfile

        from gravion_trainner.parameters import (
            count_parameters_in_json_file,
        )

        counters = (
            count_parameters_in_json_file,
            gravion_trainner.count_parameters_in_npz_file,
            gravion_trainner.count_catalog_parameters,
        )
        for bad in ("a\x00b.json", "\ud800.json", "\udc00.json"):
            for counter in counters:
                with self.assertRaisesRegex(
                    ValueError, "lone surrogates or null bytes"
                ):
                    counter(bad)
            with self.assertRaisesRegex(
                ValueError, "lone surrogates or null bytes"
            ):
                gravion_trainner.count_parameters_in_paths([bad])
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(os.fsencode(tmp), b"w\xff.json")
            with open(raw, "wb") as handle:
                handle.write(b'{"w": [1, 2, 3]}')
            escaped = os.fsdecode(raw)
            self.assertEqual(count_parameters_in_json_file(escaped), 3)
            self.assertEqual(
                gravion_trainner.count_parameters_in_paths([escaped])[
                    "current_parameters"
                ],
                3,
            )
            missing = gravion_trainner.count_parameters_in_paths(
                [os.path.join(tmp, "nope.json")]
            )
            self.assertEqual(missing["current_parameters"], 0)
            self.assertEqual(len(missing["missing"]), 1)

    def test_oversized_integer_json_takes_the_file_verdict(self):
        # Regression: an integer past the int-from-string
        # digit limit in a weights, catalog, baseline or
        # history JSON file leaked that raw limit error
        # naming no file, as the dataset loader already
        # wraps it; each file now takes its valid-JSON
        # verdict, while a repeated key keeps its own
        # verdict and clean files still count or run.
        import contextlib
        import io
        import os
        import tempfile

        from gravion_trainner.cli import main
        from gravion_trainner.parameters import (
            count_parameters_in_json_file,
        )

        big = "9" * 5000
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, content):
                path = os.path.join(tmp, name)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(content)
                return path

            with self.assertRaisesRegex(
                ValueError, "Weights file must contain valid JSON"
            ):
                count_parameters_in_json_file(
                    write("w.json", '{"w": [' + big + "]}")
                )
            with self.assertRaisesRegex(
                ValueError, "Catalog file must contain valid JSON"
            ):
                gravion_trainner.count_catalog_parameters(
                    write(
                        "c.json",
                        '{"models": [{"id": "m",'
                        ' "parameter_count": ' + big + "}]}",
                    )
                )
            with self.assertRaisesRegex(ValueError, "repeats key"):
                count_parameters_in_json_file(
                    write("dup.json", '{"w": [1], "w": [2]}')
                )
            self.assertEqual(
                count_parameters_in_json_file(
                    write("ok.json", '{"w": [1, 2]}')
                ),
                2,
            )
            records = write(
                "r.jsonl",
                '{"prompt": "hi there", "intent": "greet",'
                ' "expected_contains": ["hi"], "output": "hi"}\n',
            )
            for argv, verdict in (
                (
                    [
                        "accuracy",
                        "--records",
                        records,
                        "--baseline",
                        write("base.json", '{"x": ' + big + "}"),
                        "--output",
                        os.path.join(tmp, "out.json"),
                    ],
                    "Baseline file must contain valid JSON",
                ),
                (
                    [
                        "checkpoint",
                        "--history",
                        write("hist.json", '{"x": ' + big + "}"),
                        "--current",
                        "a",
                    ],
                    "History file must contain valid JSON",
                ),
            ):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    self.assertEqual(main(argv), 2)
                self.assertIn(verdict, stderr.getvalue())


class GravionTrainnerSurrogateTextRegressionTests(unittest.TestCase):
    def test_surrogate_model_output_takes_named_verdict(self):
        # A lone-surrogate output scored as a real
        # answer and was echoed into evaluate,
        # dialogue and regression reports, crashing
        # the first UTF-8 report write with a raw
        # codec error instead of recording the
        # responder failure it is.
        import json

        from gravion_trainner.evaluator import EvalCase
        from gravion_trainner.improvement import (
            check_mistake_regressions,
            dialogue_cross_check,
        )

        with self.assertRaisesRegex(
            ValueError, "Model output must not contain lone surrogates"
        ):
            gravion_trainner.score_output("hi \ud800", ["hi"])

        class SurrogateClient:
            model = "fake-1"

            def complete(self, prompt):
                return "hi \ud800"

        case = EvalCase("c1", "hello friend", ["hi"], "x")
        with self.assertRaisesRegex(
            ValueError, "Model output must not contain lone surrogates"
        ):
            gravion_trainner.evaluate([case], SurrogateClient())
        dialogue = dialogue_cross_check(
            [case],
            {"a": lambda prompt: "hi \ud800", "b": lambda prompt: "hi"},
        )
        self.assertEqual(dialogue["results"][0]["failures"], {"a": "ValueError"})
        self.assertEqual(dialogue["results"][0]["outputs"]["a"], "")
        json.dumps(dialogue, ensure_ascii=False).encode("utf-8")
        regression = check_mistake_regressions(
            [
                {
                    "prompt": "p one",
                    "rejected": "bad",
                    "corrected": "good",
                    "route": "r",
                }
            ],
            lambda prompt: "good \ud800",
        )
        self.assertEqual(regression["results"][0]["failure"], "ValueError")
        self.assertEqual(regression["results"][0]["output"], "")
        json.dumps(regression, ensure_ascii=False).encode("utf-8")
        # Real unicode output still scores.
        self.assertEqual(
            gravion_trainner.score_output("héllo hi", ["hi"])["score"], 1.0
        )

    def test_surrogate_case_text_takes_named_verdict(self):
        # A lone-surrogate prompt or expected phrase
        # loaded cleanly from JSONL and fingerprinted
        # for direct callers, then the split write
        # back to JSONL failed with a raw codec error
        # and no files, instead of the line verdict.
        import tempfile

        from gravion_trainner.evaluator import EvalCase, case_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            for name, line, verdict in (
                (
                    "prompt.jsonl",
                    '{"id": "c1", "prompt": "hello \\ud800 friend",'
                    ' "expected_contains": ["hi"]}\n',
                    "prompt must not contain lone surrogates",
                ),
                (
                    "expected.jsonl",
                    '{"id": "c1", "prompt": "hello friend",'
                    ' "expected_contains": ["h\\ud800i"]}\n',
                    "expected_contains must not contain lone surrogates",
                ),
            ):
                path = Path(tmp) / name
                path.write_text(line, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, verdict):
                    gravion_trainner.load_dataset(path)
            clean = Path(tmp) / "clean.jsonl"
            clean.write_text(
                '{"id": "c1", "prompt": "hello\\u200bfriend",'
                ' "expected_contains": ["hi"]}\n',
                encoding="utf-8",
            )
            self.assertEqual(len(gravion_trainner.load_dataset(clean)), 1)
        with self.assertRaisesRegex(
            ValueError, "case prompt must not contain lone surrogates"
        ):
            case_fingerprint(
                EvalCase("c1", "hello \ud800 friend", ["hi"], "x")
            )
        with self.assertRaisesRegex(
            ValueError, "case expected phrases must not contain lone surrogates"
        ):
            case_fingerprint(EvalCase("c1", "hello friend", ["h\ud800i"], "x"))
        # Invisible-but-encodable prompt text still
        # fingerprints, as the loader still loads it.
        self.assertTrue(
            case_fingerprint(EvalCase("c1", "hello\u200bfriend", ["hi"], "x"))
        )


class GravionTrainnerUnassignedAndOrphanIdentityRegressionTests(
    unittest.TestCase
):
    def test_unassigned_or_private_use_case_identity_refused(self):
        # An unassigned or private-use character in a
        # case id or intent loaded, fingerprinted and
        # deduped cleanly, showing as a box or blank
        # in listings while comparing as a different
        # identity, as project identities already
        # refuse it by name.
        import tempfile

        from gravion_trainner.evaluator import EvalCase, case_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            for name, line, verdict in (
                (
                    "pua-id.jsonl",
                    '{"id": "c\\ue0001", "prompt": "hello friend",'
                    ' "expected_contains": ["hi"], "intent": "greet"}\n',
                    "id must not contain unassigned or private-use",
                ),
                (
                    "unassigned-intent.jsonl",
                    '{"id": "c1", "prompt": "hello friend",'
                    ' "expected_contains": ["hi"],'
                    ' "intent": "greet\\u0378"}\n',
                    "intent must not contain unassigned or private-use",
                ),
                (
                    "noncharacter-id.jsonl",
                    '{"id": "c\\ufffe1", "prompt": "hello friend",'
                    ' "expected_contains": ["hi"], "intent": "greet"}\n',
                    "id must not contain unassigned or private-use",
                ),
            ):
                path = Path(tmp) / name
                path.write_text(line, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, verdict):
                    gravion_trainner.load_dataset(path)
            clean = Path(tmp) / "clean.jsonl"
            clean.write_text(
                '{"id": "caf\\u00e9-1", "prompt": "hello friend",'
                ' "expected_contains": ["hi"],'
                ' "intent": "\\u0928\\u092e\\u0938\\u094d\\u0924\\u0947"}\n',
                encoding="utf-8",
            )
            loaded = gravion_trainner.load_dataset(clean)
            self.assertEqual(loaded[0].case_id, "café-1")
            self.assertEqual(loaded[0].intent, "नमस्ते")
        with self.assertRaisesRegex(
            ValueError, "case intent must not contain unassigned"
        ):
            case_fingerprint(
                EvalCase("c1", "hello friend", ["hi"], "greet\ue000")
            )
        with self.assertRaisesRegex(
            ValueError, "case id must not contain unassigned"
        ):
            gravion_trainner.dedupe_cases(
                [EvalCase("c\ue0001", "hello friend", ["hi"], "greet")]
            )
        # Real unicode identities still fingerprint
        # and dedupe.
        hindi = EvalCase("नमस्ते-1", "hello friend", ["hi"], "नमस्ते")
        self.assertTrue(case_fingerprint(hindi))
        self.assertEqual(
            len(gravion_trainner.dedupe_cases([hindi])[0]), 1
        )

    def test_orphan_combining_mark_case_identity_refused(self):
        # A combining mark with no letter before it
        # as a whole case id or intent, or after a
        # separator, loaded and deduped cleanly and
        # rendered on a dotted placeholder in
        # listings, as project identities already
        # refuse it by name.
        import tempfile

        from gravion_trainner.evaluator import EvalCase, case_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            for name, line, verdict in (
                (
                    "orphan-id.jsonl",
                    '{"id": "\\u0301", "prompt": "hello friend",'
                    ' "expected_contains": ["hi"], "intent": "greet"}\n',
                    "id must not contain orphan combining marks",
                ),
                (
                    "orphan-intent.jsonl",
                    '{"id": "c1", "prompt": "hello friend",'
                    ' "expected_contains": ["hi"],'
                    ' "intent": "greet-\\u0301x"}\n',
                    "intent must not contain orphan combining marks",
                ),
            ):
                path = Path(tmp) / name
                path.write_text(line, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, verdict):
                    gravion_trainner.load_dataset(path)
        with self.assertRaisesRegex(
            ValueError, "case intent must not contain orphan"
        ):
            case_fingerprint(
                EvalCase("c1", "hello friend", ["hi"], "\u0301")
            )
        with self.assertRaisesRegex(
            ValueError, "intent must not contain orphan"
        ):
            gravion_trainner.dedupe_cases(
                [EvalCase("c1", "hello friend", ["hi"], "greet \u0301x")]
            )
        # A mark riding on a letter in a composed
        # spelling, and Devanagari vowel signs riding
        # on their letters, still load and score.
        hindi = EvalCase("नमस्ते-1", "hello friend", ["hi"], "नमस्ते")
        self.assertTrue(case_fingerprint(hindi))
        self.assertEqual(
            gravion_trainner.score_output("héllo hi", ["hi"])["score"],
            1.0,
        )
