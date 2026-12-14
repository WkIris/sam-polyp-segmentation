"""Apply the shared dev-input compatibility change and the opt-in intervention."""

from hashlib import sha256


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected source around {old!r}")
    return source.replace(old, new)


def render(data: bytes) -> bytes:
    if sha256(data).hexdigest() != "dc1ea559765bc6557175e4e2c30ac88dece9122a10c10905bd83e1ba83cc8ad3":
        raise ValueError("Unknown source trainer")
    source = data.decode().replace("\r\n", "\n")
    pairs = [
        (
            "from evaluate_handoff import datasets\n",
            "from matched_inputs import verify_available, validation_suites, load_frozen_test_ids\n"
            "from e4_loose_prompts import replay_training_box, VERSION\n",
        ),
        (
            "    for name, expected in lock.items():\n"
            "        path = (root / name).resolve()\n"
            "        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:\n"
            "            raise ValueError(f'Missing or changed input: {name}')\n"
            "    suites = datasets(root)\n",
            "    verified = verify_available(root, lock)\n",
        ),
        (
            "    val_ids = {r['image_id'] for r in read_json(coco_root / 'val.json')['samples']}\n"
            "    test_ids = {r['image_id'] for r in read_json(coco_root / 'test.json')['samples']}\n"
            "    replay_ids = {r['image_id'] for r in replay}\n",
            "    manifest = coco_root / 'val.json'\n"
            "    val_rows = read_json(manifest)['samples']\n"
            "    suites = validation_suites(root, val_rows, manifest)\n"
            "    val_ids = {int(r['image_id']) for r in val_rows}\n"
            "    test_ids = load_frozen_test_ids(root, read_json)\n"
            "    replay_ids = {int(r['image_id']) for r in replay}\n"
            "    assert len(val_ids) == len(val_rows) == 100\n",
        ),
        (
            "PASS: {len(lock)} input hashes; train 700 + replay 300; val 150 + 100; no split overlap",
            "PASS: {verified} original hashes; 2 absent archival metadata files; train 700 + replay 300; "
            "val 150 + 100; no overlap with historical test IDs",
        ),
        (
            "    ap.add_argument('--smoke', action='store_true')\n",
            "    ap.add_argument('--smoke', action='store_true')\n"
            "    ap.add_argument('--loose', action='store_true')\n",
        ),
        (
            "    root = args.root.resolve()\n",
            "    if args.loose and args.mode != 'replay':\n"
            "        ap.error('--loose requires replay mode')\n"
            "    root = args.root.resolve()\n",
        ),
        (
            "    args.output.mkdir(parents=True, exist_ok=True)\n",
            "    config['source_trainer_sha256'] = sha(Path(__file__).with_name('train_retention.py'))\n"
            "    config['loader_sha256'] = sha(Path(__file__).with_name('matched_inputs.py'))\n"
            "    config['test_id_receipt_sha256'] = sha(root / 'reference/coco_formal_test_ids.json')\n"
            "    config['prompt_hook_sha256'] = sha(Path(__file__).with_name('e4_loose_prompts.py'))\n"
            "    if args.loose:\n"
            "        config['run_label'] = 'E4_replay_loose'\n"
            "        config['training_prompt'] += f'; {VERSION}, 25% of Kvasir boxes get 10%-25% outward per edge'\n"
            "    args.output.mkdir(parents=True, exist_ok=True)\n",
        ),
        (
            "            box = make_boxes(truth, f'train:{args.seed}:{epoch}:{record[\"domain\"]}:{record[\"image_id\"]}:{record[\"instance_id\"]}')['jitter']\n",
            "            boxes = make_boxes(truth, f'train:{args.seed}:{epoch}:{record[\"domain\"]}:{record[\"image_id\"]}:{record[\"instance_id\"]}')\n"
            "            box = boxes['jitter']\n"
            "            if args.loose:\n"
            "                box = replay_training_box(record['domain'].lower(), box, boxes['exact'], image.size,\n"
            "                                          seed=args.seed, epoch=epoch, image_id=record['image_id'])\n",
        ),
    ]
    for old, new in pairs:
        source = replace_once(source, old, new)
    return source.encode()
