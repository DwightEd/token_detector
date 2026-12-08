"""Dispatch transfer commands without expanding the main dataset CLI."""


from . import data


def run_transfer(args, command):
    from . import native_dataset

    if args.transfer_stage == 'semantic-qualify':
        from .semantic_qualification import HFGenerator, qualify

        if not args.admit_resources:
            command.error('semantic-qualify requires explicit --admit-resources before HF loading')
        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFGenerator(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-semantic':
        from .semantic_evaluation import evaluate

        evaluate(args.observations, args.panel, args.output, args.protocol)
    elif args.transfer_stage == 'qualify-verdict':
        if not args.admit_resources:
            command.error('qualify-verdict requires explicit --admit-resources before HF loading')
        from .verdict_qualification import qualify
        from .semantic_qualification import HFGenerator

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFGenerator(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-verdict':
        from .verdict_evaluation import evaluate

        evaluate(args.observations, args.panel, args.output, args.protocol)
    elif args.transfer_stage == 'qualify-typed-verdict':
        if not args.admit_resources:
            command.error('qualify-typed-verdict requires explicit --admit-resources before HF loading')
        from .typed_verdict_qualification import qualify
        from .semantic_qualification import HFGenerator

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFGenerator(args.model, identity, admit_resources=True), identity, args.donors)
    elif args.transfer_stage == 'evaluate-typed-verdict':
        from .typed_verdict_evaluation import evaluate

        evaluate(args.inputs, args.observations, args.natural_panel,
                 args.controls_panel, args.output, args.protocol)
    elif args.transfer_stage == 'qualify-focused-verdict':
        if not args.admit_resources:
            command.error('qualify-focused-verdict requires explicit --admit-resources before HF loading')
        from .focused_verdict_qualification import qualify
        from .semantic_qualification import HFGenerator

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFGenerator(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-focused-verdict':
        from .focused_verdict_evaluation import evaluate

        evaluate(args.inputs, args.observations, args.natural_panel,
                 args.controls_panel, args.output, args.protocol)
    elif args.transfer_stage == 'predict-local-nli-dataset':
        from .nli_dataset import run

        run(args)
    elif args.transfer_stage == 'qualify-nli':
        if not args.admit_resources:
            command.error('qualify-nli requires explicit --admit-resources before HF loading')
        from .nli_qualification import HFEntailment, qualify

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFEntailment(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-nli':
        from .nli_evaluation import evaluate

        evaluate(args.inputs, args.observations, args.natural_panel,
                 args.controls_panel, args.model, args.output, args.protocol)
    elif args.transfer_stage == 'qualify-designed-focus':
        if not args.admit_resources:
            command.error('qualify-designed-focus requires explicit --admit-resources before HF loading')
        from .designed_focus_qualification import qualify
        from .semantic_qualification import HFGenerator

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFGenerator(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-designed-focus':
        from .designed_focus_evaluation import evaluate

        evaluate(args.inputs, args.design, args.construction, args.observations,
                 args.output, args.protocol)
    elif args.transfer_stage == 'qualify-reconstruction':
        if not args.admit_resources:
            command.error('qualify-reconstruction requires explicit --admit-resources before HF loading')
        from .reconstruction_qualification import qualify
        from .answer_completion import HFAnswerCompletion

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFAnswerCompletion(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'qualify-masked-reconstruction':
        if not args.admit_resources:
            command.error('qualify-masked-reconstruction requires explicit --admit-resources before HF loading')
        from .masked_reconstruction_qualification import qualify
        from .answer_completion import HFAnswerCompletion

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFAnswerCompletion(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'prepare-natural-masked-inventory':
        from .natural_masked_inventory import prepare

        prepare(args.inputs, args.h010_root, args.output, args.protocol)
    elif args.transfer_stage == 'prepare-paired-scope':
        from .paired_scope_qualification import prepare

        prepare(args.inputs, args.protocol, args.model, data.read_json(args.model_identity), args.engineering, args.output)
    elif args.transfer_stage == 'qualify-paired-scope':
        if not args.admit_resources:
            command.error('qualify-paired-scope requires explicit --admit-resources before HF loading')
        from .paired_scope_qualification import qualify
        from .prefix_completion import HFPrefixCompletion

        identity = data.read_json(args.model_identity)
        qualify(args.preparation, args.output, HFPrefixCompletion(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-paired-scope':
        from .paired_scope_evaluation import evaluate

        evaluate(args.observations, args.design, args.construction, args.output)
    elif args.transfer_stage == 'analyze-masked-assignments':
        from .masked_assignment import analyze

        analyze(args.inputs, args.observations, args.model,
                args.reconstruction_review, args.output, args.protocol)
    elif args.transfer_stage == 'qualify-atomic-reconstruction':
        if not args.admit_resources:
            command.error('qualify-atomic-reconstruction requires explicit --admit-resources before HF loading')
        from .atomic_reconstruction_qualification import qualify
        from .answer_completion import HFAnswerCompletion

        identity = data.read_json(args.model_identity)
        qualify(args.inputs, args.protocol, args.output,
                HFAnswerCompletion(args.model, identity, admit_resources=True), identity)
    elif args.transfer_stage == 'evaluate-atomic-reconstruction':
        from .atomic_reconstruction_evaluation import evaluate

        evaluate(args.inputs, args.design, args.construction, args.observations,
                 args.model, args.output, args.protocol)
    elif args.transfer_stage == 'evaluate-masked-reconstruction':
        from .masked_reconstruction_evaluation import evaluate

        evaluate(args.inputs, args.design, args.construction, args.observations,
                 args.model, args.h008_review, args.output, args.protocol)
    elif args.transfer_stage == 'evaluate-reconstruction':
        from .reconstruction_evaluation import evaluate

        evaluate(args.inputs, args.design, args.construction, args.observations,
                 args.model, args.output, args.protocol)
    elif args.transfer_stage == 'analyze-reconstruction-assignments':
        from .reconstruction_assignment import analyze

        analyze(args.inputs, args.observations, args.model,
                args.reconstruction_review, args.output, args.protocol)
    elif args.transfer_stage == 'prepare-fusion':
        from .fusion_cache import export

        export(args.scores, args.native, args.prepared, args.group, args.output, args.task)
    elif args.transfer_stage == 'fuse-ranks':
        from .rank_fusion import score

        score(args.r4, args.witness, args.protocol, args.output)
    elif args.transfer_stage == 'evaluate-fusion':
        from .fusion_evaluation import evaluate

        evaluate(args.scores, args.prepared, args.output, args.repetitions, args.seed)
    elif args.transfer_stage == 'collect-span-resolution':
        from .span_resolution import collect

        collect(args.native, args.reference_scores, args.external_collection, args.protocol, args.output)
    elif args.transfer_stage == 'evaluate-span-resolution':
        from .span_resolution import evaluate

        evaluate(args.collection, args.reference_evaluation, args.external_evaluation, args.output)
    elif args.transfer_stage == 'probe-prevalence':
        from .prevalence_probe import probe

        probe(args.native, args.output, args.protocol)
    elif args.transfer_stage == 'collect-lumina':
        from .lumina_dataset import collect

        collect(args.prepared, args.model, args.reference_native, args.protocol, args.output, args.device)
    elif args.transfer_stage == 'evaluate-lumina':
        from .lumina_dataset import evaluate

        evaluate(args.collection, args.reference_scores, args.reference_evaluation, args.output)
    elif args.transfer_stage == 'collect-fullgap':
        from .fullgap_dataset import collect

        collect(args.prepared, args.model, args.protocol, args.output, args.device)
    elif args.transfer_stage == 'score-fullgap':
        from .fullgap_dataset import score

        options = {'methods': tuple(args.methods)} if args.methods else {}
        score(args.native, args.protocol, args.output, **options)
    elif args.transfer_stage == 'evaluate-fullgap':
        from .fullgap_dataset import evaluate

        evaluate(args.native, args.scores, args.output)
    elif args.transfer_stage in {'probe-native', 'local-uncertainty'}:
        from .native_response import local_uncertainty, probe_native

        stage = probe_native if args.transfer_stage == 'probe-native' else local_uncertainty
        stage(args.native, args.scores, args.protocol, args.output)
    elif args.transfer_stage == 'observe-operator-binding':
        from .operator_binding_observation import run

        report = run(args)
        print('Operator binding finite stage: ' +
              ('prepared; 0 model calls' if args.prepare_only else
               str(report['actual_counts']) + '; no AUROC or efficacy claim'))
    elif args.transfer_stage == 'observe-head-carrier-association':
        from .head_carrier_observation import run

        report = run(args)
        print('Head/carrier finite CPU stage: ' + report.get('stage', 'unknown') +
              '; no model calls, risk scores or AUROC')
    elif args.transfer_stage == 'observe-source-first-records':
        from .source_first_observation import run

        report = run(args)
        print('Source-only proposal stage: ' + report.get('stage', report.get('schema', 'unknown')) +
              '; no existing-response risk, labels or AUROC')
    elif args.transfer_stage == 'observe-operator-owner':
        from .operator_owner_observation import run

        report = run(args)
        print('Operator owner finite control: ' +
              ('prepared; 0 model calls' if args.prepare_only else
               str(report['actual_counts']) + '; constructed controls, no natural AUROC'))
    elif args.transfer_stage == 'observe-relation-scope':
        from .relation_scope_observation import run

        report = run(args)
        print(f"Finite scope contrast gate={report['primary_all_three_pass']}; counts={report['actual_counts']}; no natural AUROC")
    elif args.transfer_stage == 'observe-natural-relation':
        from .natural_relation_observation import run

        report = run(args)
        print(f"Original natural relation observations: {report['actual_counts']}; no detector evaluation")
    elif args.transfer_stage == 'observe-relation-paths':
        from .relation_intervention import run

        report = run(args)
        print(f"Scoped relation-path gate={report['scoped_mechanism_gate']}; natural detection not evaluated")
    elif args.transfer_stage == 'qualify-streamed-head':
        from .streamed_head_qualification import run

        report = run(args)
        print(f"Original head/cache/no-op qualified={report['qualified']}; no detector evaluation")
    elif args.transfer_stage == 'qualify-streamed-observer':
        from .streamed_qualification import run

        report = run(args)
        print(f"Original prefix qualified={report['all_qualified']}; no detector evaluation")
    elif args.transfer_stage == 'qualify-relation-alignment':
        from .relation_alignment import run

        report = run(args)
        print(f"Original source/token alignment: {report['status_counts']}; no detector scores")
    elif args.transfer_stage == 'inventory-relation-source':
        from .relation_observation import inventory

        report = inventory(args)
        print(f"Inventoried {report['answers']} original answers / {report['sources']} sources; no scores")
    elif args.transfer_stage == 'qualify-relation-cache':
        from .relation_cache_qualification import run

        if args.ids is not None:
            selection = data.read_json(args.ids)
            args.ids = selection.get('ids') if isinstance(selection, dict) else selection
            if not isinstance(args.ids, list):
                command.error('--ids requires a JSON array or an object with an ids array')
        elif args.all:
            args.limit = None
        report = run(args)
        print(f"Qualified replay: {report['status_counts']}; detector effectiveness not evaluated")
    elif args.transfer_stage == "collect":
        native_dataset.collect(args.output, args.fit, args.test, args.model, args.task, args.protocol, args.method)
    elif args.transfer_stage == 'probe-repairs':
        from .counterfactual_repairs import run

        run(args.native, args.output, args.protocol, args.ids)
    elif args.transfer_stage == 'collect-cached':
        native_dataset.collect_cached(args.output, args.prepared, args.cache, args.task, args.protocol)
    elif args.transfer_stage == "score":
        native_dataset.score(args.native, args.output, args.method, args.compare_r4, args.protocol, args.ablate_witness)
    elif args.transfer_stage == "evaluate":
        native_dataset.evaluate(args.native, args.scores, args.output)
    elif args.transfer_stage == 'qualify-proofs':
        native_dataset.qualify_proofs(args.native, args.output, args.protocol)
    elif args.transfer_stage == 'qualify-assertions':
        from .assertion_pilot import run

        run(args.native, args.parser_model, args.protocol, args.output,
            prepared=args.prepared, tokenizer_path=args.tokenizer,
            control_reference=args.control_reference)
    elif args.transfer_stage == 'binding-full':
        from .binding_transfer import run

        run(args.native, args.scores, args.output, args.protocol)
    elif args.transfer_stage == "binding-dependency":
        from .binding_dependency_pilot import replay, run

        if args.observations:
            if args.reference:
                command.error('A cached replay inherits its source-world reference')
            replay(args.observations, args.output, args.protocol)
        else:
            run(args.native, args.output, args.protocol, args.reference)
    elif args.transfer_stage == "constraint-pilot":
        from .constraint_pilot import run

        run(args.native, args.output, args.protocol, args.factorial, args.binding)
    elif args.transfer_stage == "collect-relational":
        from .relational_transfer import collect

        collect(args.native, args.output, args.protocol, args.ids)
    else:
        from .transfer_diagnostics import diagnose

        if args.transfer_stage == "compare-relational":
            diagnose(args.native, args.scores, args.output, args.protocol,
                     method='relational', worlds=args.worlds)
        elif args.transfer_stage == "fit-shared-prior":
            diagnose(args.native, args.scores, args.output, args.protocol, method='prior_fit')
        elif args.transfer_stage == "explore-shared":
            diagnose(args.native, args.scores, args.output, args.protocol, method='hierarchy')
        elif args.transfer_stage == "compare-pooling":
            diagnose(args.native, args.scores, args.output, args.protocol, method='pooling')
        else:
            diagnose(args.native, args.scores, args.output, args.protocol, args.constraint_chain)
