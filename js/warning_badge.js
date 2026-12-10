import { app } from "../../../scripts/app.js";

const LOAD_NODES = new Set(["LoadExr", "LoadExrSequence", "ImageLoader"]);
const REFRESH = "coco_refresh_badge";

// Show `warnings`, a list of short texts, as one badge on a load node. An empty list removes the badge.
function showWarnings(node, warnings) {
    node.cocoWarnings = warnings;
    refreshBadge(node);
    node.setDirtyCanvas(true, true);
}

// Nodes 2.0 evaluates a badge again only when something reactive that it read has changed.
// node.properties is reactive; the key is gone again before anything can save it.
function refreshBadge(node) {
    node.properties[REFRESH] = true;
    delete node.properties[REFRESH];
}

function warningBadge(node) {
    void node.properties[REFRESH]; // see refreshBadge
    const text = (node.cocoWarnings ?? []).join(" | ");
    return new LGraphBadge({ text: text && `⚠ ${text}`, fgColor: "#1a1a1a", bgColor: "#f0b429" });
}

// The warnings in a node's `ui` output, which utils/ui_warnings.py makes.
function warningsOf(output) {
    const warnings = [];
    // More than one entry when the node ran once per item of an input list.
    const negative = output?.coco_negative_values ?? [];
    if (negative.length) {
        const lowest = Math.min(...negative.map((entry) => Number(entry.lowest)));
        const frames = negative.reduce((sum, entry) => sum + (entry.frames ?? 0), 0);
        const plain = lowest <= -0.001 && lowest > -1e6; // the rest has too many digits without an exponent
        const value = !Number.isFinite(lowest) ? "-Inf" : plain ? Number(lowest.toPrecision(3)) : lowest.toExponential(2);
        // Short ("fr": frames), because Nodes 2.0 puts the badge inside the node, next to the pack's name.
        warnings.push(frames ? `${frames} fr, min ${value}` : `min ${value}`);
    }
    return warnings;
}

app.registerExtension({
    name: "CocoTools.WarningBadge",
    nodeCreated(node) {
        if (!LOAD_NODES.has(node.comfyClass)) return;
        node.badges.push(() => warningBadge(node));
        const onExecuted = node.onExecuted;
        node.onExecuted = function (output) {
            onExecuted?.apply(this, arguments);
            showWarnings(this, warningsOf(output));
        };
        // Undo puts a new node in the place of one with the same id, and Nodes 2.0 keeps showing the
        // old node's badge until that one is refreshed.
        const onRemoved = node.onRemoved;
        node.onRemoved = function () {
            onRemoved?.apply(this, arguments);
            refreshBadge(this);
        };
    },
    // Undo and switching workflow tabs make new nodes and restore their outputs, as the previews need.
    afterLoadGraph() {
        for (const graph of [app.rootGraph, ...app.rootGraph.subgraphs.values()]) {
            for (const node of graph.nodes) {
                if (!LOAD_NODES.has(node.comfyClass)) continue;
                const id = graph === app.rootGraph ? node.id : `${graph.id}:${node.id}`;
                showWarnings(node, warningsOf(app.nodeOutputs[id]));
            }
        }
    },
});
