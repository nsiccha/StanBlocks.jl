window.AoV = window.AoV || {
    // Literal table keys and Vega-Lite access paths are different spellings.
    // Picker inputs and AoV metadata keep table keys; encodings use paths.
    _fieldRef: function(name) { return String(name).replace(/[\\.[\]'\"]/g, '\\$&'); },
    _fieldName: function(field) {
        return typeof field === 'string' ? field.replace(/\\([\\.[\]'\"])/g, '$1') : field;
    },
    views: {},
    _pending: {},
    _signals: {},
    _liveRows: {},
    _specRows: {},
    _origSpecs: {},
    _droppedLegends: {},
    _embedOpts: {},
    _results: {},
    _els: {},
    _viewports: {},
    _embedTok: {},
    _gens: {},
    _genSeq: 0,
    // The spec the current view was embedded from (resize/fit re-embeds
    // read it; update_spec swaps new data into it), the picker's current
    // channel-assignment builder, and the last applied remap mapping.
    _cur: {},
    _pickers: {},
    // config(frame=…) players: the frames, the shown frame, play state and
    // timer, and the controls element of each framed plot (see _frameSetup).
    _frames: {},
    _mappings: {},
    // The host-theme config each plot was last embedded with (JSON), and
    // the re-embed that applies a changed one (see refreshTheme).
    _themeKeys: {},
    _reembeds: {},
    // Per plot, a function that builds the spec and embed options of its
    // shown drawing in the colours of a given element (see _lightImageURL).
    _redraws: {},
    // Work in progress, not plot state: like _inFlight, a job outlives
    // dispose until its embed settles, so a replacement cannot overlap it.
    // One active render and at most one (newest) requested render per id.
    _renderJobs: {},
    // The tooltip looks written so far (look → theme name, see _tooltipTheme),
    // their stylesheet, and the tooltip handler for a cell chart per theme.
    _tipThemes: {},
    _tipStyle: null,
    _cellTips: {},
    // vega-embed's tooltip handler per tooltip option, for a plot whose
    // tooltips name each facet panel's own axis title (_panelTooltip).
    _tipHandlers: {},
    // Keyed highlights (AoV.highlight): each plot's match test and the
    // revision its view's `aov_highlight` signal shows. Hovers: the mark
    // under the pointer, and the key it announced to its link group.
    _highlights: {},
    _hovers: {},
    // Touch input: the press in progress, the tooltip a tap left open, and
    // when the browser last emulated mouse events after one (see _attachTouch).
    _touches: {},
    // Container-sized plots last embedded while their container offered no
    // width (a hidden tab panel, a closed <details>; see _measurableAgain).
    _unmeasured: {},
    // Coloured ribbons drawn either as ribbons or as point-intervals: both
    // drawings, the one shown, and the overlap score (see setRibbonView).
    _ribbonViews: {},
    // The observers that keep a plot's scroll frame keyboard-reachable while
    // it scrolls (see _syncScrollFrame).
    _scrollFrames: {},
    // A map's pan and zoom ({k, x, y} of its `aov_zoom` signal), carried into
    // the re-embeds of its element (see _mapZoom).
    _mapZooms: {},
    // A two-finger gesture on a map in progress (see _mapPinchStart).
    _mapPinches: {},
    // A config(legend_zoom=true) plot's zoom plan and colour legends (see
    // _legendZoomWatch).
    _legendZooms: {},
    // Plots whose reader turned their "Show intervals" switch off (see
    // _withIntervals).
    _intervalsHidden: {},
    // A figure an htmx swap brought under the id of the plot on the page,
    // waiting for the swap to end to take that plot's drawing over (see
    // _adoptAfterSwap).
    _adopting: {},
    // A fitted plot's top and bottom symbol legends, keyed by the scales
    // each shows: the entries last drawn, so every embed lays each out in
    // as many columns as fit its budget (see _fitLegends).
    _legendFits: {},
    // The layouts a fitted plot that overflowed its frame switched to, each
    // with the widest budget it was needed at (see _applyFitRemedy).
    _fitRemedies: {},
    // A `DataAspect()` plot's ratio of its x span to its y span, as last
    // drawn (see _fitAspect).
    _dataAspects: {},
    // The readable plot (panel) width a fitted plot's texts in the
    // categories of its horizontal band scales need, once measured wider
    // than their categories (see _fitBandTexts).
    _bandFloors: {},
    // Per-plot data/legend/domain swap plan captured at embed time (_withLiveRows)
    // so same-structure data swaps (_swapData) skip re-compiling with Vega-Lite.
    _swapPlans: {},

    // Every map keyed by plot id; dispose() clears each. A new per-plot
    // map belongs in this list.
    _perPlotState: ['views', '_results', '_els', '_viewports', '_embedTok', '_gens', '_pending',
        '_signals', '_liveRows', '_specRows', '_origSpecs', '_droppedLegends',
        '_embedOpts', '_observers', '_computedWidths', '_corrections', '_correctedRegime',
        '_cur', '_pickers', '_mappings', '_themeKeys', '_reembeds', '_redraws', '_frames',
        '_highlights', '_hovers', '_touches', '_unmeasured', '_ribbonViews', '_scrollFrames',
        '_mapZooms', '_mapPinches', '_readouts', '_refPending', '_adopting', '_legendZooms', '_intervalsHidden',
        '_keyedShown', '_legendFits', '_fitRemedies', '_dataAspects', '_bandFloors', '_swapPlans', '_dataLinks'],

    // Whether the runtime sizes this spec to its container: Julia's
    // `_embed_spec` marks a responsive layered/faceted/per-column spec with
    // `_aov.fitWidth`; a single view keeps VL's `width: "container"`, with or
    // without `_aov`. `_aov` alone is no sizing marker: it also carries
    // legend, theme and ribbon metadata, and a plot with an authored width
    // (`width=`, `fit_width=false`) keeps that width and is never re-embedded
    // on resize.
    _fitSized: function(spec) {
        return !!(spec && ((spec._aov && spec._aov.fitWidth) || spec.width === 'container'));
    },

    // A wrap facet (`layout=`) whose column count AoV chose itself: Julia's
    // `_apply_wrap_default!` writes AoG's near-square count and marks it
    // `_aov.autoColumns`. In the browser the row takes as many panels as fit the
    // plot's width instead (_wrapColumns), re-wrapping when that width changes.
    // An authored count (`config(columns=N)`, `wrapped(cols=N)`) carries no
    // marker and is never changed. A wrap given per-panel Y scales is a
    // `concat` of its panels (`_per_wrap_y_concat!`), wrapped the same way.
    _autoColumns: function(spec) {
        return !!(spec && spec._aov && spec._aov.autoColumns && (this._wrapField(spec) || this._isPanelWrap(spec)));
    },

    // A `layout=` facet given per-panel Y scales: a `concat` of one view per
    // panel, each recording its wrap value (`_aovPanel`).
    _isPanelWrap: function(spec) {
        return !!(spec && Array.isArray(spec.concat) && this._panelKids(spec));
    },

    // The field of a wrap facet: the operator's `facet.field`, or a single
    // view's `encoding.facet.field`.
    _wrapField: function(spec) {
        if (spec.facet) return spec.facet.field || null;
        var f = spec.encoding && spec.encoding.facet;
        return (f && f.field) || null;
    },

    // How many distinct values `field` takes in `rows` (0 without rows).
    _distinctCount: function(rows, field) {
        if (!Array.isArray(rows) || !field) return 0;
        field = this._fieldName(field);
        var seen = {};
        rows.forEach(function(r) { if (r && r[field] !== undefined) seen[r[field]] = true; });
        return Object.keys(seen).length;
    },

    // Vega-Lite's default plot width (`config.view.continuousWidth`): what an
    // automatic facet wrap counts per container-sized panel (_wrapColumns),
    // and the narrowest a plot is drawn beside legends that could move above
    // it (_fitCorrection).
    _PLOT_WIDTH_DEFAULT: 200,

    // Panels per row for an auto-wrapped facet in `budget` px: each panel at its
    // authored width, or Vega-Lite's 200px default for a container-sized plot
    // (whose cells then stretch to fill the row), plus the facet spacing, ~40px
    // for the y axis on the left and ~6px of x-label overhang per panel
    // (measured on Vega-Lite 5.23: 170px panels take 196px each). At most one
    // row of every level; without inline rows the Julia count stays. A first
    // paint that still overshoots drops columns until it fits or reaches
    // one column (_fitCorrection). A per-panel-Y wrap (`concat`) counts its
    // panels, and every panel draws its own y axis, so each takes the ~40px.
    // A reflowed panel row (_reflowed) never takes more columns than its
    // author gave it (`_aov.maxColumns`).
    _wrapColumns: function(spec, budget, fit) {
        var wrap = this._isPanelWrap(spec);
        var n = wrap ? spec.concat.length : this._distinctCount(spec.data && spec.data.values, this._wrapField(spec));
        if (!n) return spec.columns;
        var panel = wrap ? spec.concat[0] : (spec.spec || spec);
        var cell = (!fit && typeof panel.width === 'number') ? panel.width : this._PLOT_WIDTH_DEFAULT;
        var cfg = (spec.config && (wrap ? spec.config.concat : spec.config.facet)) || {};
        var sp = wrap && spec.spacing && typeof spec.spacing === 'object' ? spec.spacing.column : spec.spacing;
        var gap = typeof sp === 'number' ? sp : (typeof cfg.spacing === 'number' ? cfg.spacing : 20);
        var k = wrap ? Math.floor((budget + gap) / (cell + 40 + gap + 6)) :
            Math.floor((budget - 40 + gap) / (cell + gap + 6));
        var most = spec._aov && spec._aov.maxColumns;
        return Math.max(1, Math.min(n, most || n, k));
    },

    // A row of facet panels that keeps the columns its author gave it while
    // they fit its frame, and otherwise reflows into fewer (snag
    // facet-panels-do-c5e27bab, decision 011uy8g): a `col=` facet without
    // `row=` (an operator's `facet.column`, or a unit's `encoding.column`),
    // and a `layout=` wrap whose count the author fixed (`wrapped(cols=N)`,
    // `config(columns=N)`; operator, encoding or per-panel-Y `concat`).
    // Returns the most columns it keeps (`n`) and, for a `col=` row, its
    // column channel; null for any other spec. An automatic wrap re-wraps
    // anyway (_autoColumns); a grid with rows cannot give up columns without
    // scrambling them, and neither can a per-column-Y `hconcat` (its rows
    // align across the children). Without inline rows the panels cannot be
    // counted, and the row stays as written.
    _reflowRow: function(spec) {
        if (!spec || typeof spec !== 'object' || this._autoColumns(spec)) return null;
        var f = spec.facet, enc = spec.encoding, col = null;
        if (this._isPanelWrap(spec)) {
            return spec.columns > 1 && spec.concat.length > 1 ? {n: spec.columns} : null;
        } else if (f && spec.spec) {
            if (f.column && !f.row && !f.field) col = f.column;
            else if (!f.field) return null;
        } else if (enc && !f && !spec.spec && !spec.layer) {
            if (enc.column && !enc.row && !enc.facet) col = enc.column;
            else if (!enc.facet) return null;
        } else {
            return null;
        }
        var n = this._distinctCount(spec.data && spec.data.values, col ? col.field : this._wrapField(spec));
        if (n < 2) return null;
        if (col) return {n: n, column: col};
        return typeof spec.columns === 'number' && spec.columns > 1 ? {n: spec.columns} : null;
    },

    // A reflowing panel row (_reflowRow) as the wrap facet `layout=` +
    // `wrapped(cols=N)` lowers to, with the count left to the browser like an
    // automatic wrap's (_wrapColumns) but never above N. A `col=` row's
    // column channel, header and all, becomes the wrap channel, and every
    // panel draws its own x axis as a `layout=` facet's do
    // (`_apply_wrap_default!`): the panels above a short last row have none
    // otherwise. An authored panel width stays.
    _reflowed: function(spec, row) {
        var out = Object.assign({}, spec);
        if (row.column) {
            if (spec.facet) {
                out.facet = row.column;
            } else {
                out.encoding = Object.assign({}, spec.encoding, {facet: row.column});
                delete out.encoding.column;
            }
            out.columns = row.n;
            out.resolve = Object.assign({}, spec.resolve);
            out.resolve.axis = Object.assign({x: 'independent'}, out.resolve.axis);
        }
        out._aov = Object.assign({}, spec._aov, {autoColumns: true, maxColumns: row.n});
        return out;
    },

    // The width a JS-sized plot is laid out in: what its container offers,
    // in layout px (`vega_head(zoom=N)`), capped by `max_width`. `null` while
    // the container offers no width (a hidden tab panel; see _measurableAgain).
    _sizingBudget: function(el, spec) {
        var offered = this._offeredWidth(el);
        if (!offered || offered < 50) return null;
        var zoom = (window.AoV && window.AoV.zoom) ? window.AoV.zoom : 1;
        var maxWidth = (spec._aov && spec._aov.maxWidth) || (window.AoV && window.AoV.maxWidth) || Infinity;
        return Math.min(Math.floor(offered / zoom), maxWidth);
    },

    // The width el's container offers it, measured with el collapsed. A
    // container that shrink-wraps its content (an auto-layout table cell, an
    // inline-block, an auto grid/flex track) is widened by the plot it holds,
    // so measuring it with the plot in place feeds each render's overshoot into
    // the next one's budget. Collapsing only the width keeps the page height,
    // so the forced layout cannot clamp the scroll position.
    _offeredWidth: function(el) {
        var parent = el.parentElement;
        if (!parent) return null;
        var width = el.style.width;
        el.style.width = '0px';
        var offered = parent.clientWidth;
        el.style.width = width;
        return offered;
    },

    // The width a container-sized plot is drawn at while its container
    // offers none: the fallback `_embed_spec` writes for a layered or faceted
    // plot. A single view's `width: "container"` gives way to it too (with
    // the padded autosize the measured width gets), since Vega-Lite would
    // warn `Width "container" only works well with autosize "fit" or
    // "fit-x"` and draw the plot 0px wide (snag embedded-a-singl-467c87d4).
    // Only the drawn spec changes: the plot stays container-sized, so it
    // re-sizes once its container offers a width (_measurableAgain).
    _FALLBACK_WIDTH: 400,
    _withFallbackWidth: function(spec) {
        if (!spec || spec.width !== 'container') return spec;
        return Object.assign({}, spec, {width: this._FALLBACK_WIDTH, autosize: Object.assign({},
            typeof spec.autosize === 'object' ? spec.autosize : {}, {type: 'pad'})});
    },

    // A container-sized plot embedded while its container offered no width
    // rendered at its fallback width (_withFallbackWidth). Whatever lays the
    // container out again — a tab panel shown on load or by a click, a
    // <details> opened — the plot re-sizes at once:
    // that is no drag-resize to coalesce, and the container may come back at
    // the width last seen before it was hidden. Measured as
    // _applyResponsiveWidth measures, so a container that still offers no
    // width (one that shrink-wraps the plot) re-embeds nothing.
    _measurableAgain: function(id, el) {
        if (!this._unmeasured[id]) return false;
        var offered = this._offeredWidth(el);
        if (!offered || offered < 50) return false;
        delete this._unmeasured[id];
        return true;
    },

    // Marks a fitted plot whose drawing is not laid out (a `display: none`
    // ancestor: hidden sibling div, closed `<details>`, inactive tab) as
    // unmeasured, clearing its stale sizing record so `_measurableAgain`
    // re-sizes it afresh once its container is shown.
    _deferUnmeasured: function(id) {
        if (this._computedWidths) delete this._computedWidths[id];
        if (this._corrections) delete this._corrections[id];
        if (this._correctedRegime) delete this._correctedRegime[id];
        this._unmeasured[id] = true;
    },

    // `budget` pins the sizing budget instead of measuring the container: the
    // post-embed correction re-sizes for the budget it measured its overshoot
    // against (see _fitCorrection).
    _applyResponsiveWidth: function(id, spec, budget) {
        // A fixed-width or unmeasurable embed leaves no sizing record behind:
        // the post-embed correction must not resize it from a previous
        // responsive embed.
        var self = window.AoV || {};
        var unsized = function() {
            if (self._computedWidths) delete self._computedWidths[id];
            return spec;
        };
        var fit = this._fitSized(spec), row = this._reflowRow(spec);
        var ratio = this._aspectRatio(id, spec);
        // A plot drawn at its authored width as written: no sizing record.
        var asWritten = !fit && !this._autoColumns(spec);
        if (asWritten && !row) return this._withAspect(unsized(), ratio);
        var el = this._elOf(id);
        if (!el) return asWritten ? this._withAspect(unsized(), ratio) : unsized();
        var containerWidth = budget;
        if (containerWidth === undefined || !el.parentElement || !el.parentElement.clientWidth) {
            containerWidth = this._sizingBudget(el, spec);
            if (containerWidth === null) {
                self._unmeasured[id] = true;
                return asWritten ? this._withAspect(unsized(), ratio) : this._withFallbackWidth(unsized());
            }
            delete self._unmeasured[id];
        }
        // A panel row that did not fit this budget, or a wider one, even with
        // its panels at the readable minimum reflows (_applyFitRemedy).
        if (row && this._remedyFor(id, 'reflow', containerWidth)) spec = this._reflowed(spec, row);
        var wrap = this._autoColumns(spec);
        if (!fit && !wrap) {
            // Authored panel widths in their authored row: drawn as written,
            // and measured once drawn, so a row wider than its frame can
            // reflow (_fitCorrection).
            self._computedWidths = self._computedWidths || {};
            self._computedWidths[id] = {kind: 'row', budget: containerWidth, regime: containerWidth + '|row'};
            return this._withAspect(spec, ratio);
        }
        var padding = 30; // approximate VL padding
        // Readable-minimum panel width; narrower viewports scroll in-frame
        // (see .aov-plot-area). Texts wider than their categories raise it
        // for their plot (_readableMin).
        var minCell = this._readableMin(id);

        // An auto-wrapped facet first takes as many columns as fit; with
        // authored panel widths that is all the runtime changes.
        if (wrap) {
            var wrapEst = this._wrapColumns(spec, containerWidth, fit);
            var wrapRegime = [containerWidth, 'wrap', wrapEst, this._wrapField(spec) || 'concat'].join('|');
            var wrapCorr = (self._corrections || {})[id];
            var wrapCols = (wrapCorr && wrapCorr.wrapRegime === wrapRegime && wrapCorr.cols) ? wrapCorr.cols : wrapEst;
            spec = Object.assign({}, spec, {columns: wrapCols,
                _aov: Object.assign({}, spec._aov, {nFacetCols: wrapCols})});
            if (!fit) {
                self._computedWidths = self._computedWidths || {};
                self._computedWidths[id] = {kind: 'wrap', nCols: wrapCols, estimate: wrapEst,
                    budget: containerWidth, regime: wrapRegime, wrapRegime: wrapRegime};
                return spec;
            }
        }

        // Classify the shape. Single views use the same measured fitting as
        // composite specs, including a bare width:"container" without _aov.
        var kind = null, nCols = 0, computed = 0;
        if (spec._aov && this._isPanelWrap(spec)) {
            // A per-panel-Y wrap (`concat`): `columns` panels to a row, each
            // written its share of the container, as the hconcat's children.
            kind = 'concat'; nCols = Math.max(1, Math.min(spec.concat.length, spec.columns || spec.concat.length));
            computed = Math.max(minCell, Math.floor((containerWidth - padding) / nCols) - padding);
        } else if (spec._aov && spec.vconcat) {
            // A `vconcat` stack (src/vconcat.jl): every panel spans the
            // container, one width for all, so their plot areas line up.
            kind = 'vconcat';
            computed = Math.max(minCell, containerWidth - padding);
        } else if (spec._aov && spec._aov.nFacetCols && spec.hconcat) {
            // hconcat of per-column facet views (per-column Y scales):
            // per-child width from container / nCols, written into every
            // child's inner spec.
            kind = 'hconcat'; nCols = spec._aov.nFacetCols;
            computed = Math.max(minCell, Math.floor((containerWidth - padding) / nCols) - padding);
        } else if (spec._aov && spec._aov.nFacetCols && spec.spec) {
            // Operator-faceted specs: per-cell width from container / nCols
            kind = 'facet'; nCols = spec._aov.nFacetCols;
            computed = Math.max(minCell, Math.floor((containerWidth - padding) / nCols) - padding);
        } else if (spec._aov && spec._aov.nFacetCols && !spec.spec) {
            // Encoding-faceted unit specs: VL sizes top-level width PER
            // CELL here, so divide the same way but write it top-level.
            kind = 'encfacet'; nCols = spec._aov.nFacetCols;
            computed = Math.max(minCell, Math.floor((containerWidth - padding) / nCols) - padding);
        } else if (fit) {
            // Row-only faceted, layered or single-view specs: one panel spans
            // the container. The width lives on the inner spec of a facet
            // operator, else at the top level; a one-layer spec's rows are an
            // encoding there, and its view holds the width in `child_width`,
            // as every encoding facet's does (_widthSignalNames; snag
            // single-layer-row-c1ef2036).
            computed = Math.max(minCell, containerWidth - padding);
            var enc = !spec.layer && spec.encoding;
            kind = spec.spec ? 'inner' : enc && (enc.row || enc.column || enc.facet) ? 'encfacet' : 'top';
        } else {
            return unsized();
        }
        var colField = spec.facet && spec.facet.column && spec.facet.column.field;
        var rowField = spec.facet && spec.facet.row && spec.facet.row.field;
        var regime = [containerWidth, kind, nCols, colField, rowField].join('|');

        // A post-embed correction (_fitCorrection) overrides the computed
        // width while its regime still matches; a resize/remap starts a
        // fresh regime and recomputes from the container.
        var corr = (self._corrections || {})[id];
        var width = (corr && corr.regime === regime) ? corr.width : computed;
        // The most a drawing that comes out short may widen to: the whole
        // frame, or a panel's share of it (_fitCorrection).
        var limit = nCols > 0 ? Math.floor(containerWidth / nCols) : containerWidth;
        // An aspect gives the plot its height from its width; an authored
        // height caps that, and narrows the plot instead (_withAspect).
        if (ratio) {
            var first = kind === 'hconcat' ? (spec.hconcat[0] || {}).spec :
                (kind === 'vconcat' || kind === 'concat') ? spec[kind][0] :
                (kind === 'facet' || kind === 'inner') ? spec.spec : spec;
            var cap = first && typeof first.height === 'number' ? Math.floor(first.height * ratio) : Infinity;
            computed = Math.min(computed, cap);
            width = Math.min(width, cap);
            limit = Math.min(limit, cap);
        }
        // Category labels broken onto two lines may need taller bands
        // (_fitBrokenLabels); an aspect keeps the plot's height.
        var broken = !ratio && this._remedyFor(id, 'breakAt', containerWidth), tall = broken && broken.tall;
        var sized = function(node) { return self._taller(self._sized(node, width, ratio), tall, spec); };

        if (kind === 'hconcat') {
            spec.hconcat.forEach(function(child) {
                if (child && child.spec) child.spec = sized(child.spec);
            });
        } else if (kind === 'vconcat' || kind === 'concat') {
            var kids = {};
            kids[kind] = spec[kind].map(sized);
            spec = Object.assign({}, spec, kids);
        } else if (kind === 'facet' || kind === 'inner') {
            spec.spec = sized(spec.spec);
        } else {
            // 'top' and 'encfacet' both write top-level width: total span
            // for plain/layered specs, per-cell width for encoding facets.
            // A container-sized single view must expose its full bounds.
            // Leaving fit-x here hides clipped titles/legends from the
            // post-paint measurement and can consume the whole plot width.
            var container = spec.width === 'container';
            spec = sized(spec);
            if (container) spec.autosize = Object.assign({},
                typeof spec.autosize === 'object' ? spec.autosize : {}, {type: 'pad'});
        }
        // A legend beside the plot moves above it while the plot could not
        // otherwise fit (_applyFitRemedy).
        var movable = this._sideLegendsMovable(spec);
        if (movable && this._remedyFor(id, 'legendTop', containerWidth)) spec = this._withTopLegends(spec);
        self._computedWidths = self._computedWidths || {};
        self._computedWidths[id] = {kind: kind, width: width, computed: computed, nCols: nCols,
            budget: containerWidth, regime: regime, wrapRegime: wrap ? wrapRegime : null, movable: movable,
            floor: minCell, limit: limit};
        return spec;
    },

    // A legend above or below a plot does not narrow with it: a symbol
    // legend's entries stand in one row, however many there are. When that
    // row was wider than the budget, the width correction below took the
    // overshoot out of the plot, gained nothing, and drew the plot at its
    // 100 px floor with the row still running past the frame (a map with a
    // seven-entry top legend in a 405 px column). So a fitted plot's top and
    // bottom symbol legends wrap their entries into as many columns as fit
    // the budget, before any width correction.
    //
    // _withLiveRows registers each top-level legend of the compiled spec
    // (_legendColumnsPatch); one with authored `columns` or a vertical
    // direction keeps its layout. After each paint _fitLegends measures the
    // registered legends as drawn and keeps their entries' widths, which do
    // not depend on the layout, so the next embed (this correction's, a
    // resize's, a theme change's) computes the columns for its own budget
    // without drawing the overflowing row first. A new spec measures afresh.
    _LEGEND_SCALES: ['fill', 'stroke', 'shape', 'size', 'opacity', 'strokeDash', 'strokeWidth'],
    _legendKey: function(scales) {
        return this._LEGEND_SCALES.filter(function(p) { return scales[p]; })
            .map(function(p) { return p + ':' + scales[p]; }).join('|');
    },

    // How many columns a measured legend takes in `budget` px: all its
    // entries in one row when that row fits, else the most columns of its
    // widest entry that fit. Linear in the entries; an exact fit for
    // unequal entries would try every column count.
    _legendColumns: function(fit, budget) {
        var room = budget - fit.pad - fit.left - 1;
        if (fit.sum + (fit.n - 1) * fit.gap <= room) return fit.n;
        return Math.max(1, Math.min(fit.n - 1, Math.floor((room + fit.gap) / (fit.widest + fit.gap))));
    },

    // The compile patch: registers every top-level legend, and gives each
    // measured one that no longer fits in one row its column count.
    _legendColumnsPatch: function(id, vg) {
        var self = this, info = (self._computedWidths || {})[id];
        var fits = self._legendFits[id] = self._legendFits[id] || {};
        var cfg = (vg.config && vg.config.legend) || {};
        (vg.legends || []).forEach(function(L) {
            var key = self._legendKey(L), fit = fits[key] || (fits[key] = {});
            // Vega's own default direction is vertical; Vega-Lite writes
            // `horizontal` for a top or bottom legend.
            fit.fixed = L.columns != null || cfg.columns != null ||
                (L.direction || cfg.direction || 'vertical') !== 'horizontal';
            if (fit.fixed || !fit.n || !info) return;
            var cols = self._legendColumns(fit, info.budget);
            if (cols < fit.n) L.columns = cols;
        });
    },

    // The compile patch that keeps the labels of a horizontal gradient within
    // it. Vega centres each on its value and makes no room for what hangs
    // past the gradient's start, so the canvas cut the outer digits and the
    // legend stated a false number (snag horizontal-gradi-806cacbf). A spec
    // carries this `dx` only for a legend it lays across itself
    // (`_fit_gradient_labels!`, src/to_vegalite.jl). The legends this runtime
    // lays across (_withTopLegends), and those of a spec without it, get it
    // here. An authored `dx` stays; a symbol legend's labels have no `perc`.
    // LOCKSTEP: `_GRADIENT_LABEL_DX` in src/to_vegalite.jl.
    _GRADIENT_LABEL_DX: "item.align === 'center' ? clamp(0, 0.27 * item.fontSize * length('' + item.text) - item.x, item.x * (1 - datum.perc) / datum.perc - 0.27 * item.fontSize * length('' + item.text)) : 0",
    _gradientLabelsPatch: function(vg) {
        var fit = {signal: 'isNumber(datum.perc) ? (' + this._GRADIENT_LABEL_DX + ') : 0'};
        var cfg = (vg.config && vg.config.legend) || {};
        (function walk(g) {
            (g.legends || []).forEach(function(L) {
                if ((L.direction || cfg.direction) !== 'horizontal') return;
                var encode = L.encode || {}, labels = encode.labels || {};
                if ((labels.enter && labels.enter.dx !== undefined) ||
                    (labels.update && labels.update.dx !== undefined)) return;
                L.encode = Object.assign({}, encode, {labels: Object.assign({}, labels,
                    {update: Object.assign({}, labels.update, {dx: fit})})});
            });
            (g.marks || []).forEach(walk);
        })(vg);
    },

    // Each top or bottom symbol legend of `view` as drawn, in the drawing's
    // layout px: its key, its entries' count, total and widest width, the
    // narrowest gap between neighbours in a row (null with one column),
    // where its entries start, where they end, and how many share a row.
    _legendRows: function(view) {
        var self = this, rows = [], pad = view.padding(), origin = view.origin();
        (function walk(item, x) {
            var mark = item.mark;
            if (mark && mark.role === 'legend') {
                if ((item.orient === 'top' || item.orient === 'bottom') && item.datum && item.datum.type === 'symbol') {
                    var row = self._legendRow(item, x + (item.x || 0));
                    if (row) rows.push(row);
                }
                return;
            }
            var group = mark && mark.marktype === 'group';
            (item.items || []).forEach(function(child) { walk(child, x + (group ? item.x || 0 : 0)); });
        })(view.scenegraph().root, (pad.left || 0) + origin[0]);
        return rows;
    },
    _legendRow: function(legend, x) {
        var block = null, entries = null;
        (legend.items || []).forEach(function(m) { if (m.role === 'legend-entry' && m.items) block = m.items[0]; });
        (block && block.items || []).forEach(function(m) { if (m.role === 'scope') entries = m.items; });
        if (!entries || !entries.length || !legend.datum.scales) return null;
        var x0 = x + (block.x || 0), firstRow = true;
        var row = {key: this._legendKey(legend.datum.scales), n: entries.length, sum: 0, widest: 0,
            gap: null, left: Infinity, right: -Infinity, cols: 0};
        // The entries of a row stand left to right, and the next row starts
        // again at the left. Their y does not tell the rows apart: a size
        // legend centres its symbols of different sizes on the row, so that
        // legend counted as one column and kept its row past the frame.
        entries.forEach(function(e, i) {
            var b = e.bounds, next = entries[i + 1];
            row.sum += b.x2 - b.x1;
            row.widest = Math.max(row.widest, b.x2 - b.x1);
            row.left = Math.min(row.left, x0 + b.x1);
            row.right = Math.max(row.right, x0 + b.x2);
            if (i > 0 && (e.x || 0) <= (entries[i - 1].x || 0)) firstRow = false;
            if (firstRow) row.cols++;
            if (next && (next.x || 0) > (e.x || 0)) {
                var gap = next.bounds.x1 - b.x2;
                row.gap = row.gap === null ? gap : Math.min(row.gap, gap);
            }
        });
        return row;
    },

    // After a paint: records each registered legend's entries and reports
    // whether one is drawn in other columns than its budget takes (then the
    // caller re-embeds). Entry widths do not change with the layout, so a
    // re-embed draws the columns computed here. Should Vega lay them out
    // otherwise, a legend stops asking after two re-embeds that did not
    // take, until it is drawn as computed again. `refits` counts the
    // re-embeds a legend asked for.
    _fitLegends: function(id, info) {
        var self = this, view = self.views[id], fits = self._legendFits[id];
        if (!view || !fits || !info.budget) return false;
        var pad = view.padding().right || 0, refit = false;
        self._legendRows(view).forEach(function(row) {
            var fit = fits[row.key];
            if (!fit || fit.fixed) return;
            var gap = row.gap !== null ? row.gap : fit.gap;
            if (gap === undefined) return;
            Object.assign(fit, {n: row.n, sum: row.sum, widest: row.widest, gap: gap, left: row.left, pad: pad});
            if (self._legendColumns(fit, info.budget) === row.cols) {
                fit.misses = 0;
                return;
            }
            if ((fit.misses || 0) >= 2) return;
            fit.misses = (fit.misses || 0) + 1;
            fit.refits = (fit.refits || 0) + 1;
            refit = true;
        });
        return refit;
    },

    // Post-embed correction for JS-sized specs. The computed cell width
    // reserves only approximate padding, while real facet chrome (row
    // headers, per-panel axes, spacing, legends) varies per spec — so the
    // first paint can overshoot the budget it was sized for. Measure the
    // rendered canvas; if it overshoots, shrink the cells by the excess
    // and remeasure via reembed(budget). Facet titles can become wider than
    // the cells as they shrink, so the first correction need not fit.
    // Every overflow correction reduces the cell width (or wrap count),
    // bounded below by the readable minimum (or one column). If shrinking
    // stops reducing the drawing, try that minimum directly. A drawing that
    // comes out short of the budget, because its chrome needs less than the
    // padding reserved for it (hidden axes, short tick labels), widens to it
    // once; should that overshoot, it goes back towards the width that fitted
    // (`fits`). After a correction, never grow within the same column count:
    // chrome thresholds could oscillate. At the minimum, an automatic wrap
    // can take fewer columns and fit their cells afresh; authored counts keep
    // their scrolling frame.
    // Re-embeds reuse the measured budget rather than measuring
    // again: in a container that grows with its content the overshooting
    // paint has already widened it, so a fresh measurement opened a new
    // regime on every pass and the corrections never ended. When cells
    // already sit at the readable minimum and no further wrapping is possible,
    // the frame's in-frame scroll takes over. Before it does, and before the
    // plot is squeezed to that minimum for nothing, the figure tries the
    // layouts of _applyFitRemedy. Legends beside the plot move above it
    // earlier still, before a shrink would leave a grid of fixed columns
    // narrower than _PLOT_WIDTH_DEFAULT per panel. A shrink that no longer
    // narrows the drawing (a title or a legend entry wider than the frame is
    // what overflows) gives the plot back its width instead of dropping it
    // to the minimum. Before any of this, category texts that overlap each
    // other turn upright or raise that minimum, whether or not the figure
    // fits its frame (_fitBandTexts). First of all, and in a figure the
    // runtime does not size too, category labels Vega-Lite stands upright
    // that fit level are drawn level, and such labels that stop fitting
    // stand up again (_fitLabelAngles).
    _fitCorrection: function(id, reembed) {
        var self = window.AoV || {};
        var info = (self._computedWidths || {})[id];
        var el = self._elOf(id);
        var drawing = el && el.querySelector('canvas.marks, svg.marks');
        if (!info) {
            if (!self._unmeasured[id] || (drawing && drawing.clientWidth)) {
                if (self._fitLabelAngles) self._fitLabelAngles(id, function() { reembed(); });
            }
            return;
        }
        if (!drawing) return;
        // A drawing inside a `display: none` ancestor has `clientWidth === 0`.
        // Measuring it would read `over = -info.budget` and widen the plot back
        // to its uncorrected width (pushing its legend past the frame once
        // shown), or miss an overflow/reflow from rows updated while hidden
        // (snag hidden-geoshape-50930aa6). Defer until the container is laid
        // out again (`_measurableAgain`).
        if (!drawing.clientWidth) {
            self._deferUnmeasured(id);
            return;
        }
        var corrected = self._correctedRegime && self._correctedRegime[id] === info.regime;
        if (self._fitLabelAngles(id, function() { reembed(info.budget, true); })) return;
        // Authored panel widths keep their row while it fits the frame; a
        // row that runs past it reflows (_applyFitRemedy). Nothing else of
        // such a plot is ours to change.
        if (info.kind === 'row') {
            if (drawing.clientWidth - info.budget > 2) self._applyFitRemedy(id, info, reembed);
            return;
        }
        // A top or bottom legend wider than the budget wraps first; it
        // would not narrow with the plot (_fitLegends).
        if (self._fitLegends(id, info)) {
            reembed(info.budget, true);
            return;
        }
        // Category labels and texts that overlap each other turn upright or
        // widen the plot, whether or not the figure fits (_fitBandTexts).
        if (self._fitBandTexts(id, info, reembed)) return;
        // Category labels a break left too close to their neighbours make
        // their bands taller (_fitBrokenLabels).
        if (self._fitBrokenLabels(id, info, reembed)) return;
        // Layout px (pre-zoom): CSS zoom scales the drawing and the budget's
        // container alike, so the factor cancels in the difference.
        var rendered = drawing.clientWidth;
        var over = rendered - info.budget;
        self._correctedRegime = self._correctedRegime || {};
        self._corrections = self._corrections || {};
        var minCell = self._readableMin(id);
        var perCell = (info.kind === 'facet' || info.kind === 'encfacet' || info.kind === 'hconcat' ||
            info.kind === 'concat') && info.nCols > 0;
        // A drawing can also need less room than it was given: the padding
        // _applyResponsiveWidth reserves for each panel and for the row is a
        // guess, too much for hidden axes or short tick labels (snag
        // on-algebraofvega-02179d03: a row of two maps left 56px of its frame
        // empty), and a relayout can free room, as when a mark at the
        // domain's edge was drawn past the frame for some rows, then not.
        // The plot widens by what it falls short of its frame, never past its
        // share of it (`limit`), so the width follows the chrome both ways.
        // An empty plot does not widen: the room its missing tick labels free
        // comes back with its first rows, so widening it would only replace
        // the view twice (keyed removal of the last group, then its return).
        if (over < -2) {
            if (corrected || info.kind === 'wrap' || !(info.limit > info.width)) return;
            if (!self._drawsMarks(self.views[id])) return;
            var grow = perCell ? Math.floor(-over / info.nCols) : Math.floor(-over);
            var wider = Math.min(info.limit, info.width + grow);
            if (wider <= info.width) return;
            self._correctedRegime[id] = info.regime;
            self._corrections[id] = {regime: info.regime, width: wider,
                wrapRegime: info.wrapRegime, cols: info.nCols, fits: info.width};
            reembed(info.budget);
            return;
        }
        // A fitted figure fits exactly: even a 1px overshoot gives its frame
        // a horizontal scrollbar. The budget is already floored to whole
        // layout px (_sizingBudget), so no rounding slack is needed. A shrink
        // rarely gains 1:1 (a map's plot 86px narrower drew 84px narrower),
        // and a 2px slack here left such figures 2px past their frame (snag
        // fitted-figure-2p-068e80f3); the next pass takes the rest.
        if (over <= 0) return;
        var previous = self._corrections[id];
        // A drawing just widened to its frame can overshoot it: a wider plot
        // may take longer tick labels. It goes back by the overshoot, at most
        // to the width that fitted, and no other layout is tried for it.
        if (corrected && previous && previous.fits < info.width) {
            self._corrections[id] = Object.assign({}, previous, {width: Math.max(previous.fits,
                info.width - Math.ceil(perCell ? over / info.nCols : over))});
            reembed(info.budget);
            return;
        }
        // A shrink that gained nothing gave the plot its width back: what
        // overflows is not the plot, and the frame scrolls by it. Only a
        // relayout whose chrome overflows further corrects again.
        if (previous && previous.stuck && previous.regime === info.regime) {
            if (corrected) {
                previous.stuckOver = over;
                return;
            }
            if (over <= (previous.stuckOver === undefined ? over : previous.stuckOver) + 2) return;
            delete self._corrections[id];
            previous = null;
        }
        // Columns this correction cannot change: an authored count, a facet
        // grid's, or an automatic wrap down to one column.
        var fixedColumns = !info.wrapRegime || info.nCols <= 1;
        if (info.kind === 'wrap' || (info.wrapRegime && info.width <= minCell)) {
            // Authored widths stay; fitted cells have exhausted their readable
            // width. In either case only an automatic count may be reduced.
            if (info.nCols <= 1) {
                self._applyFitRemedy(id, info, reembed);
                return;
            }
            var cols = Math.max(1, Math.min(info.nCols - 1,
                Math.floor(info.nCols * info.budget / rendered)));
            self._correctedRegime[id] = info.regime;
            self._corrections[id] = {wrapRegime: info.wrapRegime, cols: cols};
            reembed(info.budget);
            return;
        }
        // Even with the plot at the readable minimum the chrome beside it
        // would not fit: try another layout before squeezing the plot.
        if (fixedColumns) {
            var span = perCell ? info.nCols * info.width : info.width;
            var least = perCell ? info.nCols * minCell : minCell;
            if (rendered - span + least > info.budget + 2 && self._applyFitRemedy(id, info, reembed)) return;
        }
        var shrink = perCell ? Math.ceil(over / info.nCols) : Math.ceil(over);
        // A drawing that grew while its plot narrowed changed for another
        // reason, such as the rows a data change brought in between: that
        // shrink's gain is unknown, so the overflow is corrected afresh.
        // Read as a gain, it dropped the plot to the readable minimum.
        if (corrected && previous && previous.previousWidth > info.width &&
                rendered <= previous.previousRendered + 2) {
            // Use the observed width reduction when fixed-size titles or
            // labels kept some columns from shrinking with their cells.
            var gain = (previous.previousRendered - rendered) / (previous.previousWidth - info.width);
            if (!(gain > 0.05) && fixedColumns) {
                // Narrowing the plot no longer narrows the figure. Another
                // layout may still help; otherwise the plot takes back the
                // width it had and the frame scrolls by what overflows.
                if (self._applyFitRemedy(id, info, reembed)) return;
                self._correctedRegime[id] = info.regime;
                self._corrections[id] = {regime: info.regime, width: previous.previousWidth,
                    wrapRegime: info.wrapRegime, cols: info.nCols, stuck: true};
                reembed(info.budget);
                return;
            }
            shrink = gain > 0 ? Math.max(shrink, Math.ceil(over / gain)) : info.width - minCell;
        }
        var newWidth = Math.max(minCell, info.width - shrink);
        if (newWidth >= info.width) {
            // At the readable minimum and still over.
            if (fixedColumns) self._applyFitRemedy(id, info, reembed);
            return;
        }
        // Legends beside the plot would leave it narrower than a plot's
        // default width: they move above it instead, and the plot keeps the
        // frame (snag legend-beside-sq-8c1be884, decision 172xv1x).
        if (fixedColumns && newWidth < self._PLOT_WIDTH_DEFAULT &&
                self._applyFitRemedy(id, info, reembed, true)) return;
        self._correctedRegime[id] = info.regime;
        self._corrections[id] = {regime: info.regime, width: newWidth,
            wrapRegime: info.wrapRegime, cols: info.nCols,
            previousWidth: info.width, previousRendered: rendered};
        reembed(info.budget);
    },

    // A plot's aspect, its width over its height (`config(axis=(; aspect=…))`,
    // Julia's `_axis_aspect`): a number, or for `DataAspect()` the ratio of its
    // drawn x span to its y span once measured (_fitAspect); else null.
    _aspectRatio: function(id, spec) {
        var a = spec && spec._aov && spec._aov.aspect;
        if (typeof a === 'number' && a > 0) return a;
        var m = a === 'data' && this._dataAspects[id];
        return m ? m.ratio : null;
    },
    // A plot node at `width`, with the height its aspect gives that width.
    _sized: function(node, width, ratio) {
        var out = Object.assign({}, node, {width: width});
        if (ratio) out.height = Math.max(1, Math.round(width / ratio));
        return out;
    },
    // A plot of authored width with an aspect: its height follows that
    // width, within an authored height, which narrows the plot instead.
    _withAspect: function(spec, ratio) {
        if (!ratio || !spec) return spec;
        var key = spec.spec ? 'spec' : null, node = key ? spec.spec : spec;
        if (typeof node.width !== 'number') return spec;
        var width = node.width;
        if (typeof node.height === 'number') width = Math.min(width, Math.floor(node.height * ratio));
        var out = this._sized(node, width, ratio);
        return key ? Object.assign({}, spec, {spec: out}) : out;
    },
    // A `DataAspect()` plot draws one data unit as long on both axes: its
    // height is its width times its y span over its x span. The spans are
    // the domains of its x and y scales as drawn (on a log scale, in decades),
    // so the first drawing re-embeds with that height once, and later ones
    // only when the ratio moves by more than 1% (a nice domain can change
    // with the height), at most three times per spec. A plot with no linear
    // or log x and y scale shared by its panels keeps its height. Returns
    // whether it re-embedded.
    _fitAspect: function(id, view, reembed) {
        var spec = (this._cur[id] || {}).spec;
        if (!view || !spec || !spec._aov || spec._aov.aspect !== 'data') return false;
        var span = function(name) {
            var scale;
            try { scale = view.scale(name); } catch (e) { return null; }
            if (!scale || typeof scale.domain !== 'function' || (scale.type !== 'linear' && scale.type !== 'log')) return null;
            var d = scale.domain(), a = +d[0], b = +d[d.length - 1];
            if (scale.type === 'log') { a = Math.log10(Math.abs(a)); b = Math.log10(Math.abs(b)); }
            var v = Math.abs(b - a);
            return isFinite(v) && v > 0 ? v : null;
        };
        var x = span('x'), y = span('y');
        if (!x || !y) return false;
        var ratio = x / y, prev = this._dataAspects[id];
        if (prev && (Math.abs(prev.ratio / ratio - 1) < 0.01 || prev.count >= 3)) return false;
        this._dataAspects[id] = {ratio: ratio, count: (prev ? prev.count : 0) + 1};
        var info = (this._computedWidths || {})[id];
        reembed(info ? info.budget : undefined);
        return true;
    },

    // A fitted figure that would overflow its frame with its plot at the
    // readable minimum, or whose overflow shrinking the plot no longer
    // reduces, tries these layouts in turn before its frame scrolls (snag
    // viewed-portfolio-6a804061, decision 00dn89i):
    // 0. a row of facet panels whose columns are the author's (_reflowRow)
    //    reflows into as many as fit, never more than it had (_reflowed;
    //    snag facet-panels-do-c5e27bab, decision 011uy8g). Its columns then
    //    drop to one before the next layouts are tried (_fitCorrection). A
    //    row of authored panel widths gets this layout alone;
    // 1. its legends beside the plot, when none has an authored `orient`,
    //    move above it (_withTopLegends), where their entries wrap into as
    //    many columns as fit (_legendColumnsPatch) and several legends stack;
    // 2. a horizontal axis title wider than its plot that reaches past the
    //    frame breaks at its spaces into the fewest lines no wider than the
    //    room the plot has (_titleBreakAt, _titleBreaksPatch; snag
    //    bottom-legend-an-fd567a78), and so does a facet's column title
    //    wider than its panels, the x title they share included (snag
    //    on-a-phone-one-c-1e3eb131). A narrower frame that still needs it
    //    breaks it into more lines. It comes before the legends below: a
    //    title reaching left of the axes pushes the plot, and every legend
    //    laid out from its edge, to the right;
    // 3. legends above or below the plot, when one reaches past the frame,
    //    start at the figure's left edge instead of the plot's, so the room
    //    under a column of row names is theirs too (_bandLegendsPast,
    //    _legendFramePatch). An authored `orient` stays: only where the
    //    legend starts changes;
    // 4. a legend title that still reaches past the frame (on a moved or
    //    authored top/bottom legend after step 3, or an authored side legend)
    //    breaks at its spaces into the fewest lines that fit
    //    (_legendTitleBreakAt, _legendTitleBreaksPatch; snag
    //    continuous-colou-6ebf7c55, design 14h801u);
    // 5. long labels break onto two lines at the space nearest their middle
    //    (_labelBreakAt, _labelBreaksPatch): the category labels of a left or
    //    right axis, the labels of a legend beside the plot or one whose
    //    entries reach past the frame, and a facet panel's label wider than
    //    its panel that reaches past the frame. A category label it breaks
    //    is centred on its tick, and bands too low for it grow taller
    //    (_fitBrokenLabels; snag a-row-faceted-do-15a7d040).
    // Every word stays. Each is tried once and kept for its budget and every
    // narrower one, so a narrower resize draws it at once and a wider one
    // tries without it.
    // The legends beside the plot also move, alone (`legendsOnly`), before
    // the plot would be narrowed below _PLOT_WIDTH_DEFAULT to make room for
    // them (snag legend-beside-sq-8c1be884, decision 172xv1x): with only the
    // floor as the trigger, a 423 px frame drew a square map 121 px wide
    // beside its legends while a 383 px frame drew it 330 px wide below
    // them. A figure whose plot keeps that width beside its legends and fits
    // its frame gets none of these layouts. A panel row never reflows for
    // that: only one that would not fit even at the minimum does. Returns
    // whether it re-embedded for one.
    _applyFitRemedy: function(id, info, reembed, legendsOnly) {
        var self = this, view = self.views[id];
        if (!view) return false;
        var budget = info.budget, rem = self._fitRemedies[id] = self._fitRemedies[id] || {};
        var titles = self._remedyFor(id, 'titleBreak', budget), titleAt;
        var legendTitles = self._remedyFor(id, 'legendTitleBreak', budget), legendTitleAt;
        if (!legendsOnly && !self._remedyFor(id, 'reflow', budget) && self._reflowRow((self._cur[id] || {}).spec)) {
            rem.reflow = {budget: budget};
        } else if (info.kind === 'wrap' || info.kind === 'row') {
            return false;
        } else if (!self._remedyFor(id, 'legendTop', budget) && info.movable && self._sideLegends(view)) {
            rem.legendTop = {budget: budget};
        } else if (legendsOnly) {
            return false;
        } else if ((titleAt = self._titleBreakAt(view, info)) && !(titles && titleAt >= titles.at)) {
            rem.titleBreak = {budget: titles ? titles.budget : budget, at: titleAt};
        } else if (!self._remedyFor(id, 'legendLeft', budget) && self._bandLegendsPast(view, budget)) {
            rem.legendLeft = {budget: budget};
        } else if ((legendTitleAt = self._legendTitleBreakAt(id, view, info)) && !(legendTitles && legendTitleAt >= legendTitles.at)) {
            rem.legendTitleBreak = {budget: legendTitles ? legendTitles.budget : budget, at: legendTitleAt};
        } else if (!self._remedyFor(id, 'breakAt', budget)) {
            var at = self._labelBreakAt(view, budget);
            if (!at) return false;
            rem.breakAt = {budget: budget, at: at};
        } else {
            return false;
        }
        // The new layout is sized afresh, and compiled into the spec: a
        // relayout's in-place width signal cannot draw it. A row of authored
        // widths had no correction to drop.
        if (self._corrections) delete self._corrections[id];
        if (self._correctedRegime) delete self._correctedRegime[id];
        reembed(budget, true);
        return true;
    },
    _remedyFor: function(id, name, budget) {
        var r = (this._fitRemedies[id] || {})[name];
        return r && budget <= r.budget ? r : null;
    },

    // The readable minimum of a fitted plot's width (of each panel's, in a
    // facet or a concatenation): 100 px, or the width its texts in the
    // categories of a horizontal band scale need, once measured
    // (_fitBandTexts).
    _readableMin: function(id) {
        return Math.max(100, this._bandFloors[id] || 0);
    },

    // The texts `view` draws in the categories of its horizontal band and
    // point scales, in the drawing's layout px:
    // - `labels`, one entry per top or bottom axis on such a scale: its
    //   scale and orient, the scale's step, its widest label and its tallest
    //   (an upright label's length), whether every label is horizontal
    //   (`flat`) or every one upright, and whether two neighbours overlap.
    //   A label Vega hid (`labelOverlap`) does not count;
    // - `cells`, keyed by scale, for the text marks such a scale places
    //   (`x: {scale, band}`: a heat map's values, labels on bars): the
    //   scale's step and the widest text.
    _bandTexts: function(id, view) {
        var vg = (this._results[id] || {}).vgSpec, placed = {}, steps = {};
        (function walk(g) {
            (g.marks || []).forEach(function(m) {
                var x = m.type === 'text' && m.encode && m.encode.update && m.encode.update.x;
                if (x && !Array.isArray(x) && typeof x.scale === 'string' && m.name) placed[m.name] = x.scale;
                if (m.type === 'group') walk(m);
            });
        })(vg || {});
        var stepOf = function(name) {
            if (!(name in steps)) {
                var s = null;
                try { s = name ? view.scale(name) : null; } catch (e) { s = null; }
                steps[name] = s && typeof s.step === 'function' && s.step() > 0 ? s.step() : null;
            }
            return steps[name];
        };
        var shown = function(item) {
            return item.bounds && item.opacity !== 0 && item.text != null &&
                [].concat(item.text).join('').trim() !== '';
        };
        var labels = [], cells = {};
        (function walk(node) {
            var mark = node.mark, role = mark && mark.role;
            if (role === 'axis') {
                var scale = node.datum && node.datum.scale, step = stepOf(scale);
                if (!step || (node.orient !== 'top' && node.orient !== 'bottom')) return;
                var items = [];
                (function collect(n) {
                    if (n.mark && n.mark.role === 'axis-label') {
                        if (shown(n)) items.push(n);
                        return;
                    }
                    (n.items || []).forEach(collect);
                })(node);
                if (!items.length) return;
                items.sort(function(a, b) { return a.bounds.x1 - b.bounds.x1; });
                var entry = {scale: scale, orient: node.orient, step: step, widest: 0, tall: 0,
                    flat: true, upright: true, overlap: false};
                items.forEach(function(l, i) {
                    var angle = (((l.angle || 0) % 180) + 180) % 180;
                    if (angle !== 0) entry.flat = false;
                    if (angle !== 90) entry.upright = false;
                    entry.widest = Math.max(entry.widest, l.bounds.x2 - l.bounds.x1);
                    entry.tall = Math.max(entry.tall, l.bounds.y2 - l.bounds.y1);
                    if (i > 0 && items[i - 1].bounds.x2 > l.bounds.x1 + 0.5) entry.overlap = true;
                });
                labels.push(entry);
                return;
            }
            if (mark && mark.marktype === 'text' && role === 'mark' && placed[mark.name]) {
                var name = placed[mark.name], st = stepOf(name);
                if (st && shown(node)) {
                    var c = cells[name] || (cells[name] = {step: st, widest: 0});
                    c.widest = Math.max(c.widest, node.bounds.x2 - node.bounds.x1);
                }
                return;
            }
            (node.items || []).forEach(walk);
        })(view.scenegraph().root);
        return {labels: labels, cells: cells};
    },

    // Texts in the categories of a fitted plot's horizontal band scales
    // that run into each other, whether or not the figure fits its frame:
    // ten "0–10%" labels set horizontal under a 265 px plot, a heat map's
    // values in 18 px columns (snag plot-narrowed-to-fa563390, decision
    // 1uuwtcu). After a paint:
    // 1. an axis whose labels the author set horizontal, two of which
    //    overlap, draws them upright (_labelsUprightPatch): Vega-Lite's own
    //    angle for a category axis whose author sets none. It is kept for
    //    its budget and every narrower one; a wider frame tries the labels
    //    horizontal again;
    // 2. texts still wider than their categories (a heat map's values, or
    //    upright labels in categories narrower than a line) raise the
    //    plot's readable minimum (_readableMin) to the width at which the
    //    widest fits its category with 4 px to spare. The plot is drawn at
    //    least that wide; a figure that then overflows its frame tries the
    //    layouts of _applyFitRemedy as at the fixed minimum, and its frame
    //    scrolls by what remains.
    // A figure whose texts fit their categories is drawn as before. Authored
    // panel widths and automatic wraps keep their widths. Labels the runtime
    // drew level itself are _fitLabelAngles's, not the author's. Returns
    // whether it re-embedded.
    _fitBandTexts: function(id, info, reembed) {
        var self = this, view = self.views[id];
        if (!view || !info.width || info.kind === 'wrap' || info.kind === 'row') return false;
        var texts = self._bandTexts(id, view), budget = info.budget;
        var ours = ((self._fitRemedies[id] || {}).labelsLevel || {}).axes || {};
        var flat = texts.labels.filter(function(a) { return a.flat && a.overlap && !ours[a.scale + '|' + a.orient]; });
        if (flat.length && !self._remedyFor(id, 'labelsUpright', budget)) {
            var axes = {};
            flat.forEach(function(a) { axes[a.scale + '|' + a.orient] = true; });
            var rem = self._fitRemedies[id] = self._fitRemedies[id] || {};
            rem.labelsUpright = {budget: budget, axes: axes};
            // As a layout of _applyFitRemedy: sized afresh, compiled in.
            if (self._corrections) delete self._corrections[id];
            if (self._correctedRegime) delete self._correctedRegime[id];
            reembed(budget, true);
            return true;
        }
        var ratio = 1;
        texts.labels.forEach(function(a) {
            if (a.upright && a.overlap) ratio = Math.max(ratio, (a.widest + 4) / a.step);
        });
        Object.keys(texts.cells).forEach(function(k) {
            var c = texts.cells[k];
            if (c.widest > c.step + 0.5) ratio = Math.max(ratio, (c.widest + 4) / c.step);
        });
        if (ratio <= 1) return false;
        // A plot its aspect keeps narrower than the minimum (_withAspect)
        // cannot reach a higher one: it is not raised again.
        var floor = Math.ceil(info.width * ratio);
        if (floor <= self._readableMin(id) + 1) return false;
        self._bandFloors[id] = floor;
        // The plot is sized afresh against the new minimum.
        if (self._corrections) delete self._corrections[id];
        if (self._correctedRegime) delete self._correctedRegime[id];
        reembed(budget, true);
        return true;
    },

    // The compile patch for the upright labels of _fitBandTexts: each top
    // or bottom axis it names draws its labels at 270°, aligned to their
    // tick as Vega-Lite aligns its own upright labels (`right` under the
    // plot, `left` above it, baseline `middle`), in place of any angle,
    // align or baseline of the author's.
    _labelsUprightPatch: function(id, vg) {
        var info = (this._computedWidths || {})[id];
        var r = info && this._remedyFor(id, 'labelsUpright', info.budget);
        if (!r) return;
        this._patchLabelAxes(vg, r.axes, function(a) {
            return {labelAngle: 270, labelAlign: a.orient === 'top' ? 'left' : 'right', labelBaseline: 'middle'};
        });
    },

    // The compile patch for the level labels of _fitLabelAngles: each top or
    // bottom axis it names draws its labels at 0°, centred on their tick,
    // hanging under the plot (baseline `top`) or standing on it (`bottom`),
    // as Vega-Lite draws labels an author sets level.
    _labelsLevelPatch: function(id, vg) {
        var r = (this._fitRemedies[id] || {}).labelsLevel;
        if (!r) return;
        this._patchLabelAxes(vg, r.axes, function(a) {
            return {labelAngle: 0, labelAlign: 'center', labelBaseline: a.orient === 'top' ? 'bottom' : 'top'};
        });
    },

    // Each axis of a compiled spec, in every panel, that `axes` names
    // (`scale|orient`) takes the label angle, align and baseline `props(axis)`
    // gives, in place of those of its own label encode.
    _patchLabelAxes: function(vg, axes, props) {
        (function walk(g) {
            (g.axes || []).forEach(function(a, i) {
                if (!axes[a.scale + '|' + a.orient]) return;
                var out = Object.assign({}, a, props(a));
                var lu = a.encode && a.encode.labels && a.encode.labels.update;
                if (lu && (lu.angle || lu.align || lu.baseline)) {
                    var update = Object.assign({}, lu);
                    delete update.angle;
                    delete update.align;
                    delete update.baseline;
                    out.encode = Object.assign({}, a.encode,
                        {labels: Object.assign({}, a.encode.labels, {update: update})});
                }
                g.axes[i] = out;
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
    },

    // Category labels Vega-Lite stands upright by default although they
    // would fit level: groups "1" to "5" read sideways under a plot with
    // room for them, where Makie and `sdraw` draw them level (snag
    // aov-x-label-angl-ade320d5, design decision 08nuoo5). After a paint,
    // in any figure the runtime draws, whatever sizes it:
    // 1. labels it drew level that a narrower frame or new rows leave
    //    overlapping, or wider than their category, stand upright again.
    //    That axis is tried level again only once its categories are wider,
    //    or its longest label shorter, than when it stood up;
    // 2. otherwise each top or bottom axis of a band or point scale
    //    (_bandTexts) whose labels stand upright is drawn level
    //    (_labelsLevelPatch) when its longest label fits each category with
    //    4 px to spare, in every panel that draws it. Not in a figure that
    //    sets an x label angle of its own (_xLabelAngleAuthored), nor on an
    //    axis _fitBandTexts stood upright.
    // One change per paint; returns whether it re-embedded (`reembed()`).
    // Labels on number and date axes and on y axes keep their angle, as do
    // `vsave` files, which Vega-Lite draws alone.
    _fitLabelAngles: function(id, reembed) {
        var self = this, view = self.views[id];
        if (!view || !self._bandAxisIn((self._results[id] || {}).vgSpec)) return false;
        var axes = {};
        self._bandTexts(id, view).labels.forEach(function(a) {
            var k = a.scale + '|' + a.orient, b = axes[k];
            if (!b) { axes[k] = Object.assign({}, a); return; }
            b.step = Math.min(b.step, a.step);
            b.widest = Math.max(b.widest, a.widest);
            b.tall = Math.max(b.tall, a.tall);
            b.flat = b.flat && a.flat;
            b.upright = b.upright && a.upright;
            b.overlap = b.overlap || a.overlap;
        });
        var rem = self._fitRemedies[id] || {}, level = rem.labelsLevel, up = rem.labelsUpright;
        var keys = Object.keys(axes), changed = false;
        if (level) keys.forEach(function(k) {
            var a = axes[k];
            if (!level.axes[k] || !a.flat || !(a.overlap || a.widest > a.step + 0.5)) return;
            delete level.axes[k];
            level.refused[k] = {step: a.step, widest: a.widest};
            changed = true;
        });
        if (!changed && !self._xLabelAngleAuthored((self._cur[id] || {}).spec)) keys.forEach(function(k) {
            var a = axes[k], no = level && level.refused[k];
            if (!a.upright || (level && level.axes[k]) || (up && up.axes[k]) || a.tall + 4 > a.step) return;
            if (no && a.step <= no.step + 0.5 && a.tall >= no.widest - 0.5) return;
            level = rem.labelsLevel = level || {axes: {}, refused: {}};
            level.axes[k] = true;
            self._fitRemedies[id] = rem;
            changed = true;
        });
        if (changed) reembed();
        return changed;
    },

    // Whether a compiled spec draws a top or bottom axis on a band or point
    // scale, in any panel: the axes whose labels _fitLabelAngles measures.
    _bandAxisIn: function(vg) {
        var bands = {}, found = false;
        (function walk(g, outer) {
            var scoped = Object.assign({}, outer);
            (g.scales || []).forEach(function(s) { scoped[s.name] = s.type === 'band' || s.type === 'point'; });
            (g.axes || []).forEach(function(a) {
                if ((a.orient === 'top' || a.orient === 'bottom') && scoped[a.scale]) found = true;
            });
            (g.marks || []).forEach(function(m) { if (!found && m.type === 'group') walk(m, scoped); });
        })(vg || {}, bands);
        return found;
    },

    // Whether a Vega-Lite spec sets the angle of its x axes' labels anywhere:
    // on an x encoding's axis (`labelAngle`, or `angle` in its label encode),
    // in a style, or in an axis config that can reach a category x axis
    // (where `config(axis=(; xticklabelrotation))` writes it).
    _X_ANGLE_CONFIGS: ['axis', 'axisX', 'axisBottom', 'axisTop', 'axisBand', 'axisPoint',
        'axisDiscrete', 'axisXBand', 'axisXPoint', 'axisXDiscrete'],
    _xLabelAngleAuthored: function(spec) {
        var angled = function(o) {
            if (!o || typeof o !== 'object') return false;
            var u = o.encode && o.encode.labels && o.encode.labels.update;
            return o.labelAngle !== undefined || !!(u && u.angle !== undefined);
        };
        var cfg = (spec && spec.config) || {}, styles = cfg.style || {};
        if (this._X_ANGLE_CONFIGS.some(function(k) { return angled(cfg[k]); }) ||
            Object.keys(styles).some(function(k) { return angled(styles[k]); })) return true;
        var found = false;
        (function walk(o, key) {
            if (found || !o || typeof o !== 'object' || key === 'data' || key === 'datasets' ||
                key === 'config' || key === '_aov') return;
            if (Array.isArray(o)) {
                for (var i = 0; i < o.length && !found; i++) walk(o[i]);
                return;
            }
            if (o.encoding && o.encoding.x && angled(o.encoding.x.axis)) {
                found = true;
                return;
            }
            Object.keys(o).forEach(function(k) { walk(o[k], k); });
        })(spec);
        return found;
    },

    // A data change whose relayout keeps the drawing's size calls no resize
    // listener (_refitOnRelayout), and a figure the runtime does not size has
    // none: once the new rows are drawn, its category labels are measured
    // again here (_fitLabelAngles). A re-embed a resize listener started for
    // the same rows has already changed the layout this reads, so the two
    // never both re-embed.
    _refitLabelAngles: function(id, view) {
        var self = this;
        if (!self._bandAxisIn((self._results[id] || {}).vgSpec)) return;
        view.runAsync().then(function() {
            var redo = self._reembeds[id];
            if (self.views[id] !== view || self._inFlight[id] || !redo) return;
            var info = (self._computedWidths || {})[id];
            var el = self._elOf(id), drawing = el && el.querySelector('canvas.marks, svg.marks');
            if (!drawing || !drawing.clientWidth) {
                if (info) self._deferUnmeasured(id);
                if (info || self._unmeasured[id]) return;
            }
            self._fitLabelAngles(id, function() { redo(info ? info.budget : undefined); });
        });
    },

    // Whether the legends of a spec stand beside the plot by default: no
    // `orient` in its legend config or on any channel's legend.
    _sideLegendsMovable: function(spec) {
        var cfg = spec.config && spec.config.legend;
        if (cfg && cfg.orient) return false;
        var authored = false;
        (function walk(o, key) {
            if (authored || !o || typeof o !== 'object' || key === 'data' || key === 'datasets' ||
                key === 'config' || key === '_aov') return;
            if (Array.isArray(o)) {
                for (var i = 0; i < o.length && !authored; i++) walk(o[i]);
                return;
            }
            if (o.legend && typeof o.legend === 'object' && o.legend.orient) {
                authored = true;
                return;
            }
            Object.keys(o).forEach(function(k) { walk(o[k], k); });
        })(spec);
        return !authored;
    },

    // The spec with its legends above the plot, stacked one under another
    // from its left edge.
    _withTopLegends: function(spec) {
        var cfg = Object.assign({}, spec.config);
        var legend = cfg.legend = Object.assign({}, cfg.legend, {orient: 'top'});
        var layout = legend.layout = Object.assign({}, legend.layout);
        layout.top = Object.assign({anchor: 'start', direction: 'vertical'}, layout.top);
        return Object.assign({}, spec, {config: cfg});
    },

    // How many legends `view` draws beside its plot.
    _sideLegends: function(view) {
        var n = 0;
        (function walk(node) {
            var mark = node.mark;
            if (mark && mark.role === 'legend') {
                if (node.orient === 'left' || node.orient === 'right') n++;
                return;
            }
            (node.items || []).forEach(walk);
        })(view.scenegraph().root);
        return n;
    },

    // Whether a legend above or below the plot of `view` reaches past the
    // budget while it starts right of the figure's left edge: Vega lays such
    // a legend out from the plot's left edge, so a column of row names beside
    // the plot pushed it out of a frame it would fit (snag
    // bottom-legend-an-fd567a78). In the drawing's layout px.
    _bandLegendsPast: function(view, budget) {
        var pad = view.padding(), origin = view.origin(), left = pad.left || 0, past = false;
        (function walk(node, x) {
            var mark = node.mark;
            if (mark && mark.role === 'legend') {
                var b = node.bounds;
                if ((node.orient === 'top' || node.orient === 'bottom') && b &&
                        x + b.x2 > budget + 1 && x + b.x1 > left + 2) past = true;
                return;
            }
            var group = mark && mark.marktype === 'group';
            (node.items || []).forEach(function(child) { walk(child, x + (group ? node.x || 0 : 0)); });
        })(view.scenegraph().root, left + origin[0]);
        return past;
    },

    // The compile patch for the legendLeft remedy: Vega anchors a top or
    // bottom legend to the figure's bounds (its axes included) instead of
    // the plot's group, so it starts at the figure's left edge. A frame the
    // author gave the layout stays.
    _legendFramePatch: function(id, vg) {
        var info = (this._computedWidths || {})[id];
        if (!info || !this._remedyFor(id, 'legendLeft', info.budget)) return;
        var cfg = vg.config = Object.assign({}, vg.config);
        var legend = cfg.legend = Object.assign({}, cfg.legend);
        var layout = legend.layout = Object.assign({}, legend.layout);
        ['top', 'bottom'].forEach(function(o) { layout[o] = Object.assign({frame: 'bounds'}, layout[o]); });
    },

    // Whether a label or title may break onto lines: only at a space, and
    // never one shorter than 12 characters or a number.
    _breakable: function(t) {
        return typeof t === 'string' && t.length >= 12 && t.indexOf(' ') > 0 &&
            isNaN(Number(t.replace(/[\s,.  ']/g, '')));
    },

    // The length above which labels break (_breakLabel), or 0 when no label
    // that widens the figure can: the longer line of the longest one. Counted
    // are the category labels of a left or right axis, which widen the
    // figure beside the plot, the labels of a legend beside the plot or
    // of one whose entries reach past the budget, and a facet panel's label
    // (_panelLabels) wider than its panel that reaches past the frame. A
    // label breaks only where _breakable allows.
    _labelBreakAt: function(view, budget) {
        var pad = view.padding(), origin = view.origin(), longest = '', breakable = this._breakable;
        var left = pad.left || 0, right = budget - (pad.right || 0);
        var categories = function(guide) {
            var name = guide.datum && guide.datum.scale, scale = null;
            try { scale = name ? view.scale(name) : null; } catch (e) { scale = null; }
            return !scale || typeof scale.bandwidth === 'function';
        };
        var labelsOf = function(guide, x, role) {
            var out = [];
            (function walk(node, x) {
                var mark = node.mark;
                if (mark && mark.role === role) {
                    out.push({text: node.text, right: x + (node.bounds ? node.bounds.x2 : 0)});
                    return;
                }
                var group = mark && mark.marktype === 'group';
                (node.items || []).forEach(function(child) { walk(child, x + (group ? node.x || 0 : 0)); });
            })(guide, x);
            return out;
        };
        (function walk(node, x) {
            var mark = node.mark, role = mark && mark.role;
            if (role === 'axis' || role === 'legend') {
                var side = node.orient === 'left' || node.orient === 'right';
                var labels = labelsOf(node, x, role + '-label');
                var counts = role === 'axis' ? side && categories(node) :
                    side || labels.some(function(l) { return l.right > budget + 1; });
                if (counts) labels.forEach(function(l) {
                    if (breakable(l.text) && l.text.length > longest.length) longest = l.text;
                });
                return;
            }
            var group = mark && mark.marktype === 'group';
            // Vega's facet grid sizes a column by its panels' labels, so a
            // label wider than its panel keeps the figure as wide however
            // narrow the panel gets: Portfolio's 49-character "Trials
            // recommending a dose above the true MTD (%)" kept a phone's
            // figure 7 px past its frame (snag on-a-phone-one-c-1e3eb131).
            if (group && (role === 'column-header' || mark.name === 'cell')) {
                var px = x + (node.x || 0);
                (node.items || []).forEach(function(m) {
                    if (m.role !== 'title') return;
                    (m.items || []).forEach(function(t) {
                        (t.items || []).forEach(function(tm) {
                            if (tm.role !== 'title-text') return;
                            (tm.items || []).forEach(function(l) {
                                if (!l.bounds || l.opacity === 0) return;
                                var x1 = px + (t.x || 0) + l.bounds.x1, x2 = px + (t.x || 0) + l.bounds.x2;
                                var text = [].concat(l.text).join(' ');
                                if (x2 - x1 > (node.width || 0) + 1 && (x2 > right + 1 || x1 < left + 1) &&
                                        breakable(text) && text.length > longest.length) longest = text;
                            });
                        });
                    });
                });
            }
            (node.items || []).forEach(function(child) { walk(child, x + (group ? node.x || 0 : 0)); });
        })(view.scenegraph().root, left + origin[0]);
        var lines = longest && this._breakLabel(longest, longest.length - 1);
        return Array.isArray(lines) ? Math.max(lines[0].length, lines[1].length) : 0;
    },

    // A label longer than `at` characters as its two lines, split at the
    // space nearest its middle; any other label as it is.
    _breakLabel: function(label, at) {
        if (typeof label !== 'string' || label.length <= at) return label;
        var mid = label.length / 2, best = -1;
        for (var i = 0; i < label.length; i++) {
            if (label[i] === ' ' && (best < 0 || Math.abs(i - mid) < Math.abs(best - mid))) best = i;
        }
        return best < 0 ? label : [label.slice(0, best), label.slice(best + 1)];
    },
    _registerBreakLabel: function() {
        if (this._breakLabelRegistered || typeof vega === 'undefined' || !vega.expressionFunction) return;
        var self = this;
        vega.expressionFunction('aovBreakLabel', function(label, at) { return self._breakLabel(label, at); });
        this._breakLabelRegistered = true;
    },

    // The compile patch for the label remedy: the category axes beside the
    // plot, every symbol legend and every facet panel's label draw their
    // labels through _breakLabel, after any `labelExpr` of their own. A
    // label text that is a field or a value stays as it is. Vega-Lite
    // compiles a panel's label to the `title` of its column header's group
    // (`column-header`), or of a wrapped facet's cell (`cell`).
    // A category label this breaks is centred on its tick (_labelLineHeight):
    // Vega draws a text's further lines below its first, so a broken label
    // hung a line below its category, over the next one's label (snag
    // a-row-faceted-do-15a7d040). A label the author's own `labelExpr`
    // makes an array of lines stays where Vega puts it.
    _labelBreaksPatch: function(id, vg) {
        var self = this, info = (this._computedWidths || {})[id];
        var r = info && this._remedyFor(id, 'breakAt', info.budget);
        if (!r) return;
        this._registerBreakLabel();
        var types = {};
        (function scales(g) {
            (g.scales || []).forEach(function(s) { types[s.name] = s.type; });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') scales(m); });
        })(vg);
        var breaks = function(guide, lineHeight) {
            var encode = guide.encode = Object.assign({}, guide.encode);
            var labels = encode.labels = Object.assign({}, encode.labels);
            var update = labels.update = Object.assign({}, labels.update), text = update.text;
            var from = !text ? 'datum.label' : text.signal;
            if (!from) return;
            var broken = 'aovBreakLabel(' + from + ', ' + r.at + ')';
            update.text = {signal: broken};
            if (lineHeight && !update.dy) update.dy = {signal: 'isArray(' + broken + ') && !isArray(' + from + ') ? ' +
                (-lineHeight / 2) + ' * (length(' + broken + ') - 1) : 0'};
        };
        (function walk(g) {
            (g.axes || []).forEach(function(a) {
                if ((a.orient === 'left' || a.orient === 'right') && (types[a.scale] === 'band' || types[a.scale] === 'point'))
                    breaks(a, self._labelLineHeight(vg, a, types[a.scale] === 'band'));
            });
            (g.legends || []).forEach(function(L) { if (L.type !== 'gradient') breaks(L); });
            (g.marks || []).forEach(function(m) {
                if (m.type !== 'group') return;
                var text = (m.role === 'column-header' || m.name === 'cell') && m.title && m.title.text;
                if (text && text.signal) m.title = Object.assign({}, m.title, {text: {signal: 'aovBreakLabel(' + text.signal + ', ' + r.at + ')'}});
                else if (typeof text === 'string') m.title = Object.assign({}, m.title, {text: self._breakLabel(text, r.at)});
                walk(m);
            });
        })(vg);
    },

    // The px between the lines of axis `a`'s labels as Vega spaces them:
    // their line height, else their font size + 2 (vega-scenegraph). Read
    // from the labels' encoding, the axis, the compiled config in Vega's
    // order (`axisBand` over `axisLeft`/`axisRight` over `axisY` over
    // `axis`), then the `guide-label` style, with Vega's 11 px font when
    // none sets one. 0 when the one that applies is not a number (a signal):
    // such labels are not centred.
    _labelLineHeight: function(vg, a, band) {
        var cfg = vg.config || {}, lu = (a.encode && a.encode.labels && a.encode.labels.update) || {};
        var side = cfg['axis' + a.orient.charAt(0).toUpperCase() + a.orient.slice(1)];
        var conf = Object.assign({}, cfg.axis, cfg.axisY, side, band ? cfg.axisBand : null);
        var style = (cfg.style || {})['guide-label'] || {};
        var first = function(encoded, prop, styled) {
            if (encoded) return 'value' in encoded ? encoded.value : NaN;
            if (a[prop] != null) return a[prop];
            if (conf[prop] != null) return conf[prop];
            return styled;
        };
        var lh = first(lu.lineHeight, 'labelLineHeight', style.lineHeight);
        if (lh == null) {
            var fs = first(lu.fontSize, 'labelFontSize', style.fontSize);
            lh = fs == null ? 13 : typeof fs === 'number' ? fs + 2 : NaN;
        }
        return typeof lh === 'number' && isFinite(lh) && lh > 0 ? lh : 0;
    },

    // Category labels the label remedy broke (_labelBreaksPatch) that run
    // into a neighbour's, or come within 4 px of it, make their plot
    // taller: its bands grow until each broken label has 4 px to spare above
    // and below. A 13-row panel 230 px high drew a two-line travel region's
    // name over the next row's in 17.7 px bands (snag
    // a-row-faceted-do-15a7d040). Measured after a paint, on each left or
    // right axis, for every two neighbouring labels one of which is broken:
    // the room they need (the upper one's extent below its tick, the lower
    // one's above its tick, and 4 px) over the distance between their ticks.
    // The largest ratio multiplies the plot's height (_taller), and is kept
    // with the break for its budget and every narrower one, so a wider frame
    // that draws the labels whole draws the plot as written. Returns whether
    // it re-embedded; at most three times for one break.
    _fitBrokenLabels: function(id, info, reembed) {
        var view = this.views[id], r = view && this._remedyFor(id, 'breakAt', info.budget);
        if (!r || (r.tallPasses || 0) >= 3 || this._aspectRatio(id, (this._cur[id] || {}).spec)) return false;
        var need = 1;
        var shown = function(item) {
            return item.bounds && item.opacity !== 0 && item.text != null &&
                [].concat(item.text).join('').trim() !== '';
        };
        (function walk(node) {
            var mark = node.mark;
            if (mark && mark.role === 'axis') {
                if (node.orient !== 'left' && node.orient !== 'right') return;
                var labels = [];
                (function collect(n) {
                    if (n.mark && n.mark.role === 'axis-label') {
                        if (shown(n)) labels.push(n);
                        return;
                    }
                    (n.items || []).forEach(collect);
                })(node);
                labels.sort(function(a, b) { return a.y - b.y; });
                for (var i = 1; i < labels.length; i++) {
                    var up = labels[i - 1], down = labels[i], apart = down.y - up.y;
                    if (!(apart > 0.5) || !(Array.isArray(up.text) || Array.isArray(down.text))) continue;
                    var room = (up.bounds.y2 - up.y) + (down.y - down.bounds.y1) + 4;
                    if (room > apart + 0.5) need = Math.max(need, room / apart);
                }
                return;
            }
            (node.items || []).forEach(walk);
        })(view.scenegraph().root);
        if (need <= 1) return false;
        r.tall = (r.tall || 1) * need;
        r.tallPasses = (r.tallPasses || 0) + 1;
        reembed(info.budget, true);
        return true;
    },

    // A plot node whose category bands are `tall` times as high
    // (_fitBrokenLabels): its authored height, or the step of its bands
    // (Vega-Lite's `config.view.discreteHeight`, 20 px by default), times
    // `tall`. A plot without a nominal or ordinal y keeps its height.
    _taller: function(node, tall, spec) {
        if (!(tall > 1) || !node || !this._discreteY(node)) return node;
        var h = node.height, view = (spec && spec.config && spec.config.view) || {};
        if (h === undefined) h = view.discreteHeight !== undefined ? view.discreteHeight :
            {step: typeof view.step === 'number' ? view.step : 20};
        if (typeof h === 'number') h = Math.ceil(h * tall);
        else if (h && typeof h === 'object' && typeof h.step === 'number') h = Object.assign({}, h, {step: Math.ceil(h.step * tall)});
        else return node;
        return Object.assign({}, node, {height: h});
    },
    // Whether a plot node (or one of its layers) maps y to categories.
    _discreteY: function(node) {
        var found = false;
        (function walk(n) {
            if (found || !n || typeof n !== 'object') return;
            var y = n.encoding && n.encoding.y;
            if (y && (y.type === 'nominal' || y.type === 'ordinal')) found = true;
            (n.layer || []).forEach(walk);
        })(node);
        return found;
    },

    // The most characters a line of a horizontal axis title may keep so
    // the title fits under its plot, or 0 when no such title overflows. A
    // title counts when it is wider than its plot and reaches past the frame
    // on the right, or is what the figure starts with on the left (it then
    // widens the figure there): a 93-character x title kept a phone's figure
    // 515 px wide (snag bottom-legend-an-fd567a78). Its lines may be as wide
    // as the plot can be once the title no longer pushes it: from where the
    // chrome left of the plot (its y axes, a legend or row headers on the
    // left) puts its left edge to the frame's right edge, within one facet
    // cell's computed width and never below the readable minimum, measured
    // in the title's own px per character. A title breaks as a label does
    // (_breakable); one already broken counts by its widest line.
    // A facet's column title counts the same way against the panels it
    // spans, from the first panel's left edge to the last one's right edge
    // (their horizontal axes), within their computed widths: the x title
    // a row of panels shares is drawn once as that title (src/panel_labels.jl),
    // and a 72-character one kept a phone's figure 414 px wide after its
    // panels reflowed to one column (snag on-a-phone-one-c-1e3eb131).
    _titleBreakAt: function(view, info) {
        var self = this, pad = view.padding(), origin = view.origin(), left = pad.left || 0, need = 0;
        var right = info.budget - (pad.right || 0), minCell = info.floor || 100, titles = [], chrome = Infinity;
        var sides = {'row-header': 1, 'row-title': 1, 'row-footer': 1};
        var heads = [], span = {x1: Infinity, x2: -Infinity};
        (function walk(node, x) {
            var mark = node.mark, role = mark && mark.role, b = node.bounds;
            if (role === 'axis' && (node.orient === 'top' || node.orient === 'bottom')) {
                var title = null, plot = x + (node.x || 0);
                (node.items || []).forEach(function(m) {
                    if (m.role === 'axis-title' && m.items && m.items[0]) title = m.items[0];
                });
                if (title && title.bounds && title.opacity !== 0) titles.push({plot: plot, range: node.range || 0, item: title});
                if (node.range > 0) {
                    span.x1 = Math.min(span.x1, plot);
                    span.x2 = Math.max(span.x2, plot + node.range);
                }
                return;
            }
            if (role === 'column-title' && mark.marktype === 'group') {
                (function text(n, x) {
                    var m = n.mark;
                    if (m && m.role === 'title-text') {
                        if (n.bounds && n.opacity !== 0) heads.push({x: x, item: n});
                        return;
                    }
                    var g = m && m.marktype === 'group';
                    (n.items || []).forEach(function(c) { text(c, x + (g ? n.x || 0 : 0)); });
                })(node, x);
                return;
            }
            if (role === 'axis' || (role === 'legend' && node.orient === 'left') || (mark && sides[mark.role] && mark.marktype === 'group')) {
                if (b && !b.empty()) chrome = Math.min(chrome, x + b.x1);
                if (role) return;
            }
            var group = mark && mark.marktype === 'group';
            (node.items || []).forEach(function(child) { walk(child, x + (group ? node.x || 0 : 0)); });
        })(view.scenegraph().root, left + origin[0]);
        var count = function(item, x1, x2, plot, range, most) {
            var lines = [].concat(item.text), text = lines.join(' '), w = x2 - x1;
            if (!self._breakable(text)) return;
            if (!(w > range + 1) || !(x2 > right + 1 || x1 < left + 1)) return;
            var chars = Math.max.apply(null, lines.map(function(l) { return String(l).length; }));
            var from = left + plot - Math.min(chrome, plot);
            var room = Math.max(minCell, Math.min(right - from, most || Infinity));
            var at = Math.max(1, Math.floor(room * chars / w));
            if (at < chars) need = need ? Math.min(need, at) : at;
        };
        titles.forEach(function(t) {
            count(t.item, t.plot + t.item.bounds.x1, t.plot + t.item.bounds.x2, t.plot, t.range, info.computed);
        });
        // The panels at their computed width: a correction may have
        // narrowed each of a row's columns since.
        var grow = info.nCols > 0 && info.computed > info.width ? info.nCols * (info.computed - info.width) : 0;
        if (span.x2 > span.x1) heads.forEach(function(h) {
            var range = span.x2 - span.x1;
            count(h.item, h.x + h.item.bounds.x1, h.x + h.item.bounds.x2, span.x1, range, range + grow);
        });
        return need;
    },

    // A title longer than `at` characters as the fewest lines of at most
    // `at` characters that its spaces allow (a word longer than that keeps a
    // line of its own), as even as they can be; any other title as it is.
    _wrapTitle: function(title, at) {
        if (typeof title !== 'string' || title.length <= at || title.indexOf(' ') < 0) return title;
        var words = title.split(' ');
        var fill = function(limit) {
            var out = [];
            words.forEach(function(word) {
                var last = out.length - 1;
                if (last >= 0 && out[last].length + 1 + word.length <= limit) out[last] += ' ' + word;
                else out.push(word);
            });
            return out;
        };
        var n = fill(at).length, lo = 1, hi = at;
        // The narrowest limit that still needs no more lines evens them out.
        while (lo < hi) {
            var mid = Math.floor((lo + hi) / 2);
            if (fill(mid).length <= n) hi = mid; else lo = mid + 1;
        }
        var lines = fill(lo);
        return lines.length > 1 ? lines : title;
    },

    // The compile patch for the title remedy: every horizontal axis title
    // and facet column title that may break (_breakable) and is longer than
    // the remedy's line length is drawn on lines (_wrapTitle). Vega-Lite
    // compiles a column title to a group of role `column-title` whose own
    // `title` it is.
    // A title that is a signal stays as it is.
    _titleBreaksPatch: function(id, vg) {
        var self = this, info = (self._computedWidths || {})[id];
        var r = info && self._remedyFor(id, 'titleBreak', info.budget);
        if (!r) return;
        (function walk(g) {
            (g.axes || []).forEach(function(a) {
                if ((a.orient === 'top' || a.orient === 'bottom') && self._breakable(a.title)) a.title = self._wrapTitle(a.title, r.at);
            });
            (g.marks || []).forEach(function(m) {
                if (m.type !== 'group') return;
                if (m.role === 'column-title' && m.title && self._breakable(m.title.text))
                    m.title = Object.assign({}, m.title, {text: self._wrapTitle(m.title.text, r.at)});
                walk(m);
            });
        })(vg);
    },

    // The most characters a line of a legend title may keep so the legend
    // fits its frame, or 0 when no breakable legend title pushes past the
    // frame (snag continuous-colou-6ebf7c55, design 14h801u). Runs after
    // legendTop and legendLeft, so a legend title that fits once moved above
    // the plot or anchored to the figure's left edge stays on one line.
    _legendTitleBreakAt: function(id, view, info) {
        var self = this, pad = view.padding(), origin = view.origin(), left = pad.left || 0;
        var right = info.budget - (pad.right || 0), rootB = view.scenegraph().root.bounds;
        var drawing = rootB && !rootB.empty() ? rootB.width() + left + (pad.right || 0) : 0;
        var overhang = drawing - info.budget;
        var active = !!self._remedyFor(id, 'legendTitleBreak', info.budget), need = 0;
        (function walk(node, x) {
            var mark = node.mark, role = mark && mark.role;
            if (role === 'legend') {
                var title = null, tx = x, restX1 = Infinity, restX2 = -Infinity;
                (function inspect(n, nx) {
                    var m = n.mark;
                    if (m && m.role === 'legend-title') {
                        if (n.bounds && !n.bounds.empty() && n.opacity !== 0) { title = n; tx = nx; }
                        return;
                    }
                    if (m && (m.role === 'legend-gradient' || m.role === 'legend-band' ||
                            m.role === 'legend-symbol' || m.role === 'legend-label')) {
                        if (n.bounds && !n.bounds.empty() && n.opacity !== 0) {
                            restX1 = Math.min(restX1, nx + n.bounds.x1);
                            restX2 = Math.max(restX2, nx + n.bounds.x2);
                        }
                        return;
                    }
                    var g = m && m.marktype === 'group';
                    (n.items || []).forEach(function(c) { inspect(c, nx + (g ? n.x || 0 : 0)); });
                })(node, x);
                if (!title || (Array.isArray(title.text) && !active)) return;
                var lines = [].concat(title.text), text = lines.join(' ');
                if (!self._breakable(text)) return;
                var x1 = tx + title.bounds.x1, x2 = tx + title.bounds.x2, w = x2 - x1;
                if (!(w > 1)) return;
                var restW = restX2 > restX1 ? restX2 - restX1 : 0;
                var side = node.orient === 'left' || node.orient === 'right';
                var past = x2 > right + 1 || (node.orient === 'left' && overhang > 1 && w > restW + 1);
                if (!past) return;
                var room = node.orient === 'left' ? Math.max(1, Math.min(right - x1, w - overhang)) :
                    Math.max(1, right - x1);
                // On a side legend, never wrap narrower than the rest of the
                // legend unless the whole frame itself is narrower.
                if (side && restW > 1) room = Math.max(room, Math.min(restW, right - left));
                var chars = Math.max.apply(null, lines.map(function(l) { return String(l).length; }));
                var at = Math.max(1, Math.floor(room * chars / w));
                if (at < chars) {
                    var wrapped = self._wrapTitle(text, at);
                    if (Array.isArray(wrapped) && wrapped.join('\n') !== lines.join('\n')) {
                        need = need ? Math.min(need, at) : at;
                    }
                }
                return;
            }
            var group = mark && mark.marktype === 'group';
            (node.items || []).forEach(function(child) { walk(child, x + (group ? node.x || 0 : 0)); });
        })(view.scenegraph().root, left + origin[0]);
        return need;
    },

    // The compile patch for the legendTitleBreak remedy: every breakable
    // legend title longer than the remedy's line length is drawn on lines
    // (_wrapTitle). A signal or authored array of lines stays as it is.
    _legendTitleBreaksPatch: function(id, vg) {
        var self = this, info = (self._computedWidths || {})[id];
        var r = info && self._remedyFor(id, 'legendTitleBreak', info.budget);
        if (!r) return;
        (function walk(g) {
            (g.legends || []).forEach(function(L) {
                if (self._breakable(L.title)) L.title = self._wrapTitle(L.title, r.at);
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
    },

    // Whether a view draws any data mark item (axes, legends and titles aside).
    _drawsMarks: function(view) {
        var drawn = false;
        (function walk(mark) {
            if (drawn || !mark) return;
            if (mark.marktype === 'group') {
                (mark.items || []).forEach(function(g) { (g.items || []).forEach(walk); });
            } else if (mark.role === 'mark' && (mark.items || []).length) {
                drawn = true;
            }
        })(view && view.scenegraph().root);
        return drawn;
    },

    // Run a view whose data changed, laying it out again. Vega sizes the
    // view (autosize padding, and the plot width of an autosize "fit-x" view)
    // only when it is embedded or resized: its `autosize.resize` is false,
    // so a plain run keeps the layout of the rows it was embedded with. A
    // plot that starts empty has no axis labels then, and its axis titles
    // and the labels new rows bring end up outside the canvas. Only data
    // changes lay out again, and a cleared zoom (_relayoutOnZoomClear);
    // pan and zoom keep the plot in place.
    _runRelayout: function(view) {
        view.resize().run();
    },

    // A JS-sized plot's chrome (axis labels, titles, legends) can overshoot
    // the budget it was sized for — on first paint, after a data relayout
    // (an empty first paint has no axis labels), or after clearing a zoom.
    // Whenever the correction is a width held in view signals
    // (_widthSignals), apply it in place on the mounted view instead of
    // re-embedding: a fresh embed of a stack or facet runs vegaEmbed once
    // and keeps its single canvas, and a data change keeps the view, its
    // canvas and its zoom (todo 0fpgozy). Only a wrap count, a legend's
    // columns, a layout remedy, an aspect ratio, or a plot whose width no
    // signal holds re-embeds. Follow-up passes run after `runAsync` settles
    // (so a zero-gain shrink whose canvas size did not move still reaches
    // its remedy or restores its width), while Vega's resize listener
    // triggers a fresh pass on a later data relayout. Returns the initial
    // fit runner (or null when the plot is not runtime-sized).
    _refitOnRelayout: function(id, view, reembed, tok, gen) {
        var self = this;
        if (!(self._computedWidths || {})[id]) return null;
        var applying = false;
        var passes = 0;
        var live = function() {
            return self.views[id] === view &&
                (!gen || self._gens[id] === gen) &&
                (!tok || self._embedTok[id] === tok);
        };
        var run = function() {
            if (!live()) return null;
            var pending = null;
            // A legend's columns or a layout remedy are compiled into the
            // spec (`legends` is true): no signal holds them.
            self._fitCorrection(id, function(budget, legends) {
                var sigs = !legends && passes < 20 && self._widthSignals(id, view);
                if (!sigs) { reembed(budget); return; }
                var width = self._corrections[id].width;
                self._computedWidths[id].width = width;
                applying = true;
                passes++;
                pending = self._runWidth(view, sigs, width).then(function() {
                    applying = false;
                    if (!live()) return;
                    self._keepDrawingSize(self._elOf(id));
                    return run();
                }, function(err) {
                    applying = false;
                    if (live()) throw err;
                });
            });
            return pending;
        };
        view.addResizeListener(function() {
            if (applying || !live()) return;
            if (self._correctedRegime) delete self._correctedRegime[id];
            passes = 0;
            var p = run();
            if (p) p.catch(function(err) { (self._console || console).error.call(console, '[' + id + ']', err); });
        });
        return function() { passes = 0; return run(); };
    },

    // The view signals holding the width a fit correction sets, when the
    // correction is a width (not a wrap count) and signals hold it: a
    // single or layered plot's `width`, a facet's `child_width`, and the
    // panel width of a composition (_panelWidthSignals). Null otherwise.
    _widthSignals: function(id, view) {
        var info = (this._computedWidths || {})[id], corr = (this._corrections || {})[id];
        if (!info || !corr || corr.width === undefined || corr.regime !== info.regime) return null;
        // A plot with an aspect changes its height with its width.
        if (this._aspectRatio(id, (this._cur[id] || {}).spec)) return null;
        var sigs = this._widthSignalNames(info.kind, (this._results[id] || {}).vgSpec);
        if (!sigs || !sigs.length) return null;
        try {
            return sigs.every(function(s) { return typeof view.signal(s) === 'number'; }) ? sigs : null;
        } catch (e) { return null; }
    },

    // The names those signals have in a compiled spec of this kind.
    _widthSignalNames: function(kind, vgSpec) {
        var sig = {top: 'width', facet: 'child_width', inner: 'child_width', encfacet: 'child_width'}[kind];
        return sig ? [sig] : this._panelWidthSignals(vgSpec);
    },

    // Runs a mounted view at another plot width, the whole of an in-place fit
    // correction. Vega encodes every mark again for it, and most of that time
    // went into each row's tooltip and aria description, texts no width
    // changes: a three-panel stack of 17,000 rows took 65 ms, and 24 ms with
    // its texts kept (snag in-place-width-c-ef30b93b). So the marks
    // _keepTextsPatch found keep theirs (`aovKept`) while this pulse runs.
    // Vega evaluates the pulse inside the `runAsync` call once no other run is
    // under way, so this waits for one as `runAsync` does, and `_widthOnly`
    // names the view for that call alone. A pulse that starts later still,
    // behind a pending load, finds it cleared and encodes everything, and so
    // does one that carries a change somebody else queued.
    _widthOnly: null,
    _runWidth: function(view, sigs, width) {
        if (view._running) {
            var self = this, next = function() { return self._runWidth(view, sigs, width); };
            return view._running.then(next, next);
        }
        var queued = view._touched;
        this._widthOnly = queued && queued.length === 0 ? view : null;
        try {
            sigs.forEach(function(sig) { view.signal(sig, width); });
            return view.resize().runAsync();
        } finally {
            this._widthOnly = null;
        }
    },

    // The compile patch for _runWidth: a data mark's tooltip and description
    // stay as they are in a pulse that only changes the plot width. Only
    // texts read from the mark's own row through _ROW_FUNCTIONS are kept,
    // and none of them where a row is itself computed from the width
    // (_rowsReadWidth) or is another mark's item.
    _keepTextsPatch: function(id, vg) {
        var self = this, info = (self._computedWidths || {})[id];
        var sigs = info && self._widthSignalNames(info.kind, vg);
        if (!sigs || !sigs.length || typeof vega === 'undefined' || !vega.expressionFunction ||
            !vega.parseExpression || self._rowsReadWidth(vg, sigs)) return;
        if (!self._keptRegistered) {
            vega.expressionFunction('aovKept', function(item, channel) {
                return self._widthOnly !== null && self._widthOnly === this.context.dataflow && item[channel] !== undefined;
            });
            self._keptRegistered = true;
        }
        (function walk(group, outer) {
            var rows = Object.create(outer);
            if (group.from && group.from.facet) rows[group.from.facet.name] = true;
            (group.data || []).forEach(function(d) { rows[d.name] = true; });
            (group.marks || []).forEach(function(m) {
                if (m.type === 'group') { walk(m, rows); return; }
                var update = m.encode && m.encode.update;
                if (!update || (m.from && m.from.data && !rows[m.from.data])) return;
                ['tooltip', 'description'].forEach(function(channel) {
                    var rules = [].concat(update[channel] || []);
                    // A text with no expression costs nothing to set again.
                    if (!rules.some(function(r) { return r.signal !== undefined; })) return;
                    if (!rules.every(function(r) {
                        return (r.test === undefined || self._readsRowOnly(r.test)) &&
                            (r.signal !== undefined ? self._readsRowOnly(r.signal) : r.value !== undefined);
                    })) return;
                    update[channel] = [{test: "aovKept(item, '" + channel + "')", signal: 'item.' + channel}].concat(rules);
                });
            });
        })(vg, Object.create(null));
    },

    // Whether a Vega expression reads nothing but `datum`: no signal, scale,
    // dataset or item, and no function whose result can change between runs,
    // as `datetime()` without arguments, the current time, does.
    _ROW_FUNCTIONS: ('isArray isBoolean isDate isDefined isFinite isNaN isNumber isObject isString isValid ' +
        'toBoolean toDate toNumber toString format timeFormat utcFormat timeUnitSpecifier ' +
        'aovNumber if length join indexof lastindexof slice reverse lower upper pad trim truncate replace split substring parseFloat parseInt ' +
        'abs ceil floor round max min pow sqrt exp log clamp ' +
        'datetime utc date day hours minutes month quarter seconds milliseconds time week dayofyear year ' +
        'utcdate utcday utchours utcminutes utcmonth utcquarter utcseconds utcmilliseconds utcweek utcdayofyear utcyear').split(' '),
    _ROW_CONSTANTS: ['datum', 'NaN', 'E', 'LN2', 'LN10', 'LOG2E', 'LOG10E', 'PI', 'SQRT1_2', 'SQRT2', 'MAX_VALUE', 'MIN_VALUE'],
    _readsRowOnly: function(expr) {
        var self = this;
        var ok = function(node) {
            if (!node || typeof node !== 'object') return true;
            if (Array.isArray(node)) return node.every(ok);
            switch (node.type) {
                case 'Literal': return true;
                case 'Identifier': return self._ROW_CONSTANTS.indexOf(node.name) !== -1;
                case 'MemberExpression': return ok(node.object) && (!node.computed || ok(node.property));
                case 'CallExpression':
                    return node.callee.type === 'Identifier' && self._ROW_FUNCTIONS.indexOf(node.callee.name) !== -1 &&
                        node.arguments.length > 0 && ok(node.arguments);
                case 'ObjectExpression': return node.properties.every(function(p) { return ok(p.value); });
                case 'ArrayExpression': return ok(node.elements);
                case 'UnaryExpression': return ok(node.argument);
                case 'BinaryExpression': case 'LogicalExpression': return ok(node.left) && ok(node.right);
                case 'ConditionalExpression': return ok(node.test) && ok(node.consequent) && ok(node.alternate);
                default: return false;
            }
        };
        try { return ok(vega.parseExpression(expr)); } catch (e) { return false; }
    },

    // Whether a dataset of the compiled spec is computed from one of the
    // width signals, directly, through another signal or through a scale.
    // It matches words, so a field that shares such a name also counts.
    _rowsReadWidth: function(vg, sigs) {
        var reads = Object.create(null), signals = [], transforms = [];
        sigs.concat('scale', 'invert', 'range', 'bandwidth', 'bandspace', 'gradient', 'copy', 'item', 'group',
            'containerSize', 'windowSize').forEach(function(n) { reads[n] = true; });
        (function walk(g) {
            (g.signals || []).forEach(function(s) {
                signals.push([s.name, JSON.stringify([s.init, s.update, s.on]).match(/[A-Za-z_$][\w$]*/g) || []]);
            });
            (g.data || []).forEach(function(d) { if (d.transform) transforms.push(d.transform); });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
        var known = function(w) { return reads[w]; };
        for (var more = true; more;) {
            more = false;
            signals.forEach(function(s) {
                if (!reads[s[0]] && s[1].some(known)) more = reads[s[0]] = true;
            });
        }
        return transforms.some(function(t) { return (JSON.stringify(t).match(/[A-Za-z_$][\w$]*/g) || []).some(known); });
    },

    // The signals a composition's panels read their width from, one per
    // panel at most: the runtime writes every panel of a `vconcat` stack,
    // a per-panel-Y wrap (`concat`) or a per-column-Y `hconcat` the same
    // width (_applyResponsiveWidth), and Vega-Lite compiles equal widths to
    // one signal, `width` for a stack and `childWidth` for a wrap, and a
    // column's facet to its own `concat_<k>_child_width`. Null when a panel
    // reads its width from anywhere else, such as a number.
    _panelWidthSignals: function(vgSpec) {
        var marks = (vgSpec && vgSpec.marks) || [], top = {}, out = [];
        ((vgSpec && vgSpec.signals) || []).forEach(function(s) { top[s.name] = true; });
        var panels = marks.filter(function(m) { return m.type === 'group' && /^concat_\d+_group$/.test(m.name || ''); });
        if (!panels.length) return null;
        for (var i = 0; i < panels.length; i++) {
            var w = panels[i].encode && panels[i].encode.update && panels[i].encode.update.width;
            var cell = panels[i].name.replace(/_group$/, '_child_width');
            var sig = w && typeof w.signal === 'string' && /^[A-Za-z_$][\w$]*$/.test(w.signal) ? w.signal :
                !w && top[cell] ? cell : null;
            if (!sig) return null;
            if (out.indexOf(sig) === -1) out.push(sig);
        }
        return out;
    },

    // A data change under a zoom lays the plot out for the zoomed axis
    // labels (_runRelayout), and clearing the zoom brings the full labels
    // back without a relayout: on a figure whose zoom narrowed its labels,
    // the y title then stood 14 px past the drawing's left edge until the
    // next data change. So the plot is laid out again when the reader
    // clears the last of its zoom selections (`grid`, `grid_p<k>`). A plot
    // last laid out unzoomed keeps its layout: the relayout changes
    // nothing. A facet whose cells zoom alone (_facetCellZoom) keeps its
    // top-level selections empty and is not covered.
    _relayoutOnZoomClear: function(id, view, vgSpec) {
        var self = this;
        var names = ((vgSpec && vgSpec.signals) || []).map(function(s) { return s.name; })
            .filter(function(n) { return self._isZoomSignal(n); });
        if (!names.length) return;
        var zoomed = function() {
            return names.some(function(n) {
                var v;
                try { v = view.signal(n); } catch (e) { return false; }
                return !!v && typeof v === 'object' && Object.keys(v).some(function(f) {
                    return Array.isArray(v[f]) && v[f].length > 0;
                });
            });
        };
        var was = zoomed();
        var heard = function() {
            var now = zoomed();
            if (was && !now) view.runAfter(function(v) { if (self.views[id] === v) self._runRelayout(v); });
            was = now;
        };
        names.forEach(function(n) { view.addSignalListener(n, heard); });
    },

    // ggplot-style "broadcast across all facet panels" pass.
    // AoV merges layered data into a single spec.data.values with a __src
    // discriminator column when outer faceting is needed. When a facet field
    // is absent from some rows (e.g. dose VLines that have no health column),
    // Vega-Lite renders them in an "undefined" facet panel.
    // This pass replicates each missing-field row across the unique values
    // of that field. Layer-level __src filters still route rows correctly.
    // Idempotent: rows that already have the field are untouched.
    _broadcastCrossSource: function(spec) {
        if (!spec || typeof spec !== 'object') return spec;
        var inner = (spec.spec && typeof spec.spec === 'object') ? spec.spec : null;

        // Collect partition fields from facet config AND sublayer
        // row/column encodings, and a wrapped (`layout=`) facet's one
        // field: the operator's `facet.field` or an `encoding.facet`
        // (snag a-wrapped-facet-b4224030). Deliberately NOT color: a
        // missing color value renders as one null group, never an
        // "undefined" panel, so replicating rows across color values only
        // overpaints identical geometry.
        var fields = [], self = this;
        var pushField = function(f) {
            var name = f && self._fieldName(f.field);
            if (name && fields.indexOf(name) === -1) fields.push(name);
        };
        if (spec.facet) { pushField(spec.facet); pushField(spec.facet.row); pushField(spec.facet.column); }
        if (spec.encoding) pushField(spec.encoding.facet);
        if (spec.hconcat) {
            spec.hconcat.forEach(function(child) {
                if (!child) return;
                if (child.facet) { pushField(child.facet.row); pushField(child.facet.column); }
                var cl = child.spec && child.spec.layer ? child.spec.layer : null;
                if (cl) cl.forEach(function(l) {
                    if (l && l.encoding) { pushField(l.encoding.row); pushField(l.encoding.column); }
                });
            });
        }
        var layers = inner && inner.layer ? inner.layer : (spec.layer || null);
        if (layers) {
            layers.forEach(function(l) {
                if (l && l.encoding) { pushField(l.encoding.row); pushField(l.encoding.column); pushField(l.encoding.facet); }
            });
        }
        if (!fields.length) return spec;

        // Find the data object whose values carry the merged rows
        var dataObj = null;
        if (spec.data && spec.data.values) dataObj = spec.data;
        else if (inner && inner.data && inner.data.values) dataObj = inner.data;
        if (!dataObj) return spec;
        var vals = dataObj.values;

        fields.forEach(function(field) {
            var uniques = [];
            var seen = {};
            for (var i = 0; i < vals.length; i++) {
                var v = vals[i];
                if (v && Object.prototype.hasOwnProperty.call(v, field)) {
                    var k = String(v[field]);
                    if (!seen[k]) { seen[k] = true; uniques.push(v[field]); }
                }
            }
            if (!uniques.length) return;

            var newVals = [];
            for (var i = 0; i < vals.length; i++) {
                var v = vals[i];
                if (!v || Object.prototype.hasOwnProperty.call(v, field)) {
                    newVals.push(v);
                } else {
                    for (var j = 0; j < uniques.length; j++) {
                        var nv = Object.assign({}, v);
                        nv[field] = uniques[j];
                        newVals.push(nv);
                    }
                }
            }
            vals = newVals;
        });
        dataObj.values = vals;

        return spec;
    },

    embed: function(id, spec, opts) {
        var el = this._plotElement(id), pending = this._adopting[id];
        if (pending) {
            // A further embed of the figure waiting to take the drawing over,
            // in the same swap (an update_spec script after it): its newest
            // spec is the one the figure shows.
            if (pending.el === el) {
                pending.spec = spec;
                pending.opts = opts;
                return pending.promise;
            }
            this._settleAdoption(id);
        }
        // A new element with the id of a plot that has a live view: an htmx
        // swap replacing that figure, or a second figure under the id.
        var old = this._els[id];
        // A viewport registration belongs to its own frame. A replacement
        // cannot adopt that observer or the previous element's drawing.
        if (old && old !== el && (this._viewports[id] || this._viewportArea(id, el))) this.dispose(id);
        if (el && old && old !== el && this.views[id] && !this._inFlight[id] &&
                !old.contains(el) && !el.contains(old) && this._keptOnSwap(id)) {
            return this._adoptAfterSwap(id, el, old, spec, opts);
        }
        return this._embed(id, this._takeRibbonViews(id, spec, false), opts, false);
    },

    // A long report keeps its definitions, captions and controls in the
    // page. Observe the reserved frame, which has a size even when empty.
    // There is no idle pass over the rest of the report.
    _viewportArea: function(id, el) {
        var area = el && el.parentElement;
        return area && area.getAttribute('data-aov-viewport') === id ? area : null;
    },
    _watchViewport: function(id, el) {
        var self = this, area = self._viewportArea(id, el);
        if (!area) return null;
        if (!window.IntersectionObserver) {
            area.style.minHeight = '';
            return null;
        }
        var slot = self._viewports[id];
        if (slot && slot.area === area) {
            slot.state = null; // a new spec, e.g. a picker remap
            return slot;
        }
        if (!self._viewportObserver) {
            self._viewportObserver = new IntersectionObserver(function(entries) {
                entries.forEach(function(entry) {
                    var area = entry.target, id = area.getAttribute('data-aov-viewport');
                    var slot = self._viewports[id];
                    if (!slot || slot.area !== area || !area.isConnected || slot.near === entry.isIntersecting) return;
                    slot.near = entry.isIntersecting;
                    if (!slot.near) return self._unmount(id, slot);
                    self._observeResize(id, self._cur[id].spec);
                    self._reembeds[id]();
                });
            }, {rootMargin: '400px 0px'});
        }
        self._viewportObserver.observe(area);
        return self._viewports[id] = {area: area, near: false, height: area.style.minHeight};
    },
    // Keep only the signals driving zoom domains and the selection stores.
    // A full getState() includes rows, old layout and pointer event objects
    // that can keep the entire previous scenegraph alive.
    _viewportState: function(result) {
        var fields = new Set(Object.values(this._zoomFieldSignals(result.vgSpec.signals)));
        fields.add(this._LEGEND_ZOOM);
        return this._selectionState(result.view, function(name, op) {
            return fields.has(name) && op.value != null;
        });
    },
    _clearViewport: function(el) {
        el.querySelectorAll('canvas.marks').forEach(function(c) { c.width = c.height = 0; });
        el.replaceChildren();
    },
    _unmount: function(id, slot) {
        var el = this._els[id], result = this._results[id];
        if (result) {
            slot.state = this._viewportState(result);
            this._saveBoundInputs(this._cur[id], result.view);
        }
        // Invalidate a running vegaEmbed. The per-id render queue serializes
        // a quick return behind it. The next draw reads width and theme anew.
        delete this._gens[id];
        delete this._themeKeys[id];
        delete this._redraws[id];
        delete this._swapPlans[id];
        delete this._specRows[id];
        this._readoutHide(id, true);
        this._stopDrawing(id);
        slot.area.style.minHeight = slot.height;
        this._clearViewport(el);
    },

    // --- A same-id swap keeps the drawing ---
    // A fragment that brings a new figure under the id of the one on the
    // page, with the same structure (a control's refresh, a part sent ahead,
    // the finished answer after them), updates that figure in place, as
    // update_spec does: the drawing, its view and what the reader set on it
    // (zoom and pan, the legend selection, the Ribbons | Intervals choice)
    // stay, and only the new rows (and the tick values axes list and the
    // domains scales fix, which often follow them) are swapped in. The
    // caption, tables and everything else around the plot come from the new
    // fragment.
    //
    // htmx runs a swapped fragment's scripts as it inserts them, before it
    // removes what they replace (HTMXObjects' first part sent ahead removes
    // the old result just before), so when the new figure's embed runs, the
    // old figure may or may not be on its way out. The take-over therefore
    // waits for the swap to end: the removal sweep, which runs when it has,
    // or the next microtask, whichever comes first (_settleAdoption). Only
    // then does the old element take the new one's place: moving it while
    // htmx is still swapping could move the very node htmx is about to
    // remove. An old figure still in the page by then was not replaced (a
    // second figure under the id), so the new figure embeds on its own, as
    // does any figure the take-over does not apply to (_adopt).
    _adoptAfterSwap: function(id, el, old, spec, opts) {
        var self = this, a = {el: el, old: old, spec: spec, opts: opts};
        a.promise = new Promise(function(resolve) { a.resolve = resolve; });
        self._adopting[id] = a;
        var later = typeof queueMicrotask === 'function' ? queueMicrotask :
            function(fn) { Promise.resolve().then(fn); };
        later(function() { if (self._adopting[id] === a) self._settleAdoption(id); });
        return a.promise;
    },
    // The waiting figure of plot `id` takes the drawing over, or embeds on
    // its own. Queued data ops and whenReady callbacks run after either.
    _settleAdoption: function(id) {
        var self = this, a = self._adopting[id];
        if (!a) return;
        delete self._adopting[id];
        var done;
        try {
            done = self._adopt(id, a) ||
                self._embed(id, self._takeRibbonViews(id, a.spec, false), a.opts, false, a.el);
        } catch (err) {
            done = Promise.reject(err);
        }
        a.resolve(done);
    },
    // The take-over, when it applies; null otherwise.
    _adopt: function(id, a) {
        var self = this, old = a.old, el = a.el, view = self.views[id], cur = self._cur[id];
        // The old figure stayed, the new one has already left, or the old
        // drawing is no longer this plot's settled live view.
        if (old.isConnected || !el.isConnected || self._els[id] !== old || !view || !cur ||
                self._inFlight[id]) return null;
        if (!self._keptOnSwap(id)) return null;
        if (JSON.stringify(self._withDefaultActions(a.opts)) !== JSON.stringify(self._embedOpts[id] || {})) return null;
        var p = self._preparedUpdate(id, a.spec);
        if (!self._sameStructure(id, p.prepared)) return null;
        // The old element, with its drawing, view and listeners, takes the new
        // one's place in the new figure.
        el.replaceWith(old);
        var done = null, swapped = self._swapData(id, view, p.prepared);
        if (swapped) {
            cur.spec = p.prepared;
            delete self._liveRows[id];
            delete self._keyedShown[id];
            self._showSelect(id);
            self._ribbonViewControls(id, old);
            self._intervalControls(id, old, cur.spec);
            // The plot sits in the new figure's area now.
            self._observeResize(id, cur.spec);
            self._watchScrollFrame(id);
            done = Promise.resolve(self._results[id]);
        } else {
            // A legend the new rows would leave empty: re-embed in place
            // (its view runs what is queued).
            done = self._embed(id, p.shown, a.opts, false, old);
        }
        self._origSpecs[id] = p.pristine;
        self._dataChanged(id);
        if (swapped) {
            var queued = self._pending[id] || [];
            delete self._pending[id];
            queued.forEach(function(fn) { fn(view); });
        }
        return done;
    },
    // Whether plot `id` can be kept across a swap. Not when the new figure's
    // own scripts set up again what keeping the old one would double or
    // contradict: a channel picker (its controls come with the new figure)
    // and signals wired to requests. A map starts at its fitted view, as a
    // swap that shows other regions (a drill-down) needs. A frame player and
    // a legend dropped for an empty domain re-embed on any new spec.
    _keptOnSwap: function(id) {
        return !(this._pickers[id] || this._mappings[id] || (this._signals[id] || []).length ||
            this._mapView(id) || this._frames[id] || this._droppedLegends[id]);
    },
    // A call that reads or changes plot `id`'s state while a swapped-in
    // figure waits to take it over settles that first, so it acts on the
    // plot the page will show.
    _settleWaiting: function(id) {
        if (this._adopting[id]) this._settleAdoption(id);
    },
    // Keep AoV's canvas default explicit: Vega-Embed 7 defaults to SVG.
    // A caller can still select SVG. Also apply the page's actions menu.
    _withDefaultActions: function(opts) {
        opts = Object.assign({renderer: 'canvas'}, opts || {});
        if (window.AoV && window.AoV.defaultActions !== undefined) {
            opts = Object.assign({}, opts, {actions: window.AoV.defaultActions});
        }
        return opts;
    },

    // --- Ribbons | Intervals ---
    // A ribbon over a few x values arrives with two drawings
    // (src/ribbon_view.jl): the spec shows the starting one and carries the
    // other as `_aov.ribbonView.alt`. Record both and return the drawing to
    // show: the starting one, or, for a new spec of the same plot (`keep`,
    // update_spec), the one the reader chose. The drawings are stored without
    // that metadata, so an update that changes only data still swaps in place.
    _takeRibbonViews: function(id, spec, keep) {
        // A new figure also starts with its intervals shown (_withIntervals).
        if (!keep) delete this._intervalsHidden[id];
        var rv = spec && spec._aov && spec._aov.ribbonView;
        var prev = this._ribbonViews[id];
        if (!rv || !rv.alt) {
            delete this._ribbonViews[id];
            return rv ? this._withoutRibbonView(spec) : spec;
        }
        var specs = {};
        specs[rv.view] = this._withoutRibbonView(spec);
        specs[rv.alt._aov.ribbonView.view] = this._withoutRibbonView(rv.alt);
        var view = keep && prev && specs[prev.view] ? prev.view : rv.view;
        this._ribbonViews[id] = {view: view, specs: specs, score: rv.score, threshold: rv.threshold,
                                 pairs: rv.pairs !== false};
        return specs[view];
    },
    _withoutRibbonView: function(spec) {
        var out = Object.assign({}, spec), aov = Object.assign({}, spec._aov);
        delete aov.ribbonView;
        if (Object.keys(aov).length) out._aov = aov; else delete out._aov;
        return out;
    },

    // Public: show plot `id` as 'ribbons' or 'intervals' (its "Ribbons |
    // Intervals" switch). The picker's channels, rows added since the first
    // render and the host theme carry over, as on a picker change. Returns
    // whether the plot has that drawing.
    setRibbonView: function(id, view) {
        this._settleWaiting(id);
        var st = this._ribbonViews[id];
        if (!st || !st.specs[view]) return false;
        if (st.view === view) return true;
        st.view = view;
        var pristine = this._cloneSpec(st.specs[view], true);
        // Rows sent since the first render: as `_refitRows` left the plot.
        if ((this._liveRows[id] || {})[this._topDataset(pristine)]) {
            this._browserFits(pristine, function(l) { return !l._aovFit.data; });
        }
        this._refreshLegendSelections(pristine);
        this._broadcastCrossSource(pristine);
        var shown = pristine;
        if (this._mappings[id]) {
            // The picker builds its spec from the stored original.
            this._origSpecs[id] = pristine;
            var mapping = this._pickers[id] ? this._pickers[id]() : this._mappings[id];
            shown = (mapping && this._remappedSpec(id, mapping)) || pristine;
        }
        var live = (this._liveRows[id] || {})[this._topDataset(pristine)];
        if (live) shown = this._withRibbonGroups(shown, live) || shown;
        this._embed(id, shown, this._embedOpts[id], true);
        this._origSpecs[id] = pristine;
        this._dataChanged(id);
        return true;
    },

    // The switch of a plot with two drawings: a pressed/unpressed pair of
    // buttons, first in its captioned figure's action row (HTMXObjects'
    // caption styles give them the row's look), else in a group right after
    // the plot (as a frame player). Removed when a new spec no longer
    // offers the point-interval drawing. Only the buttons beside this
    // element count: a figure that an htmx swap is replacing still holds
    // its own pair while the new figure's script runs (_plotElement), and
    // reusing that pair left the new figure without one.
    _ribbonViewControls: function(id, el) {
        var self = this, st = this._ribbonViews[id];
        var sel = '[data-aov-ribbon-view-for="' + id + '"]';
        var buttons = this._ownRibbonButtons(el, sel);
        if (!st) {
            buttons.forEach(function(b) {
                var group = b.parentElement;
                b.remove();
                if (group && group.classList.contains('aov-ribbon-view') && !group.children.length) group.remove();
            });
            return;
        }
        if (!buttons.length && el && el.parentNode) {
            var fig = el.closest('figure.captioned');
            var acts = fig && fig.querySelector('.caption-actions');
            var header = fig && fig.querySelector('.caption-header');
            if (!acts && header) {
                acts = document.createElement('span');
                acts.className = 'caption-actions';
                header.appendChild(acts);
            }
            var made = ['ribbons', 'intervals'].map(function(v) {
                var b = document.createElement('button');
                b.type = 'button';
                b.className = acts ? 'outline caption-action' : 'outline';
                b.dataset.view = v;
                b.setAttribute('data-aov-ribbon-view-for', id);
                b.addEventListener('click', function() { self.setRibbonView(id, v); });
                return b;
            });
            if (acts) {
                acts.insertBefore(made[1], acts.firstChild);
                acts.insertBefore(made[0], made[1]);
            } else {
                var group = document.createElement('div');
                group.className = 'aov-ribbon-view';
                group.setAttribute('role', 'group');
                made.forEach(function(b) { group.appendChild(b); });
                var host = el.parentElement && el.parentElement.classList.contains('aov-plot-area') ? el.parentElement : el;
                host.insertAdjacentElement('afterend', group);
            }
            buttons = made;
        }
        if (!buttons.length) return;
        var text = this._texts(buttons[0]);
        var pct = function(x) { return Math.round(100 * x) + '%'; };
        // Without two colour groups sharing an x (one group, as a ribbon
        // without a colour mapping) the overlap score compared nothing.
        var tip = !st.pairs ? null : st.threshold === null || st.threshold === undefined ?
            text('overlap', {score: pct(st.score)}) :
            text('overlap_auto', {score: pct(st.score), threshold: pct(st.threshold)});
        var group = buttons[0].parentElement;
        if (group && group.classList.contains('aov-ribbon-view')) group.setAttribute('aria-label', text('ribbon_view'));
        buttons.forEach(function(b) {
            b.textContent = text(b.dataset.view);
            self._nameControl(b, b.textContent);
            if (tip) b.title = tip; else b.removeAttribute('title');
            b.setAttribute('aria-pressed', String(b.dataset.view === st.view));
        });
    },
    // --- The "Show intervals" switch (src/interval_switch.jl) ---
    // A figure Julia marks `_aov.intervals` draws interval marks beside other
    // marks, each interval unit tagged `_aovInterval`. The copy an embed
    // draws gets a top-level param `aov_intervals` and a filter on every
    // tagged unit, so the switch only sets that signal: the intervals'
    // rows leave their marks and Vega-Lite's own scale domains, which fit
    // the marks still drawn (an authored domain stays), and the zoom, the
    // legend selection and the rest of the view stay as they are. The
    // reader's choice lives in `_intervalsHidden` and carries into every
    // re-embed of the plot (resize, theme, picker, Ribbons | Intervals,
    // update_spec); a new figure starts shown (_takeRibbonViews).
    _INTERVALS: 'aov_intervals',
    _intervalsOffered: function(spec) { return !!(spec && spec._aov && spec._aov.intervals === true); },
    _withIntervals: function(id, s) {
        if (!this._intervalsOffered(s)) return s;
        var name = this._INTERVALS, found = false;
        (function walk(node) {
            if (!node || typeof node !== 'object') return;
            if (Array.isArray(node)) return node.forEach(walk);
            if (node.mark && node._aovInterval === true) {
                node.transform = (node.transform || []).concat([{filter: name}]);
                found = true;
            }
            ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(k) { if (node[k]) walk(node[k]); });
            if (node.spec) walk(node.spec);
        })(s);
        if (found) s.params = (s.params || []).concat([{name: name, value: !this._intervalsHidden[id]}]);
        return s;
    },
    // Public: show (`true`) or hide (`false`) the interval marks of plot
    // `id`, as its "Show intervals" switch does. Returns whether the plot
    // offers the switch.
    setIntervals: function(id, shown) {
        this._settleWaiting(id);
        var cur = this._cur[id];
        if (!cur || !this._intervalsOffered(cur.spec)) return false;
        if (shown === false) this._intervalsHidden[id] = true; else delete this._intervalsHidden[id];
        this._intervalControls(id, this._elOf(id), cur.spec);
        var self = this, view = this.views[id];
        if (!view) return true;
        try { view.signal(this._INTERVALS); } catch (err) { return true; }
        view.signal(this._INTERVALS, shown !== false);
        // The axes refit, so their labels can change width: lay the plot
        // out again, as a data change does.
        this._runRelayout(view);
        this._refLabelsSoon(id);
        if (this._legendZooms[id]) view.runAsync().then(function() {
            if (self.views[id] === view) self._legendZoomApply(id, false);
        });
        return true;
    },
    // The switch: one pressed/unpressed button ("Show intervals"), in its
    // captioned figure's action row after any Ribbons | Intervals buttons
    // (HTMXObjects' caption styles give it the row's look), else in a group
    // after the plot and its ribbon switch. Removed when a new spec no
    // longer offers it.
    _intervalControls: function(id, el, spec) {
        var self = this, sel = '[data-aov-intervals-for="' + id + '"]';
        var buttons = this._ownIntervalButtons(el, sel);
        if (!this._intervalsOffered(spec)) {
            buttons.forEach(function(b) {
                var group = b.parentElement;
                b.remove();
                if (group && group.classList.contains('aov-intervals') && !group.children.length) group.remove();
            });
            return;
        }
        if (!buttons.length && el && el.parentNode) {
            var fig = el.closest('figure.captioned');
            var acts = fig && fig.querySelector('.caption-actions');
            var header = fig && fig.querySelector('.caption-header');
            if (!acts && header) {
                acts = document.createElement('span');
                acts.className = 'caption-actions';
                header.appendChild(acts);
            }
            var b = document.createElement('button');
            b.type = 'button';
            b.className = acts ? 'outline caption-action' : 'outline';
            b.setAttribute('data-aov-intervals-for', id);
            b.addEventListener('click', function() {
                self.setIntervals(id, b.getAttribute('aria-pressed') !== 'true');
            });
            if (acts) {
                var ribbon = acts.querySelectorAll('[data-aov-ribbon-view-for="' + id + '"]');
                var after = ribbon.length ? ribbon[ribbon.length - 1] : null;
                acts.insertBefore(b, after ? after.nextSibling : acts.firstChild);
            } else {
                var group = document.createElement('div');
                group.className = 'aov-intervals';
                group.appendChild(b);
                var anchor = el.parentElement && el.parentElement.classList.contains('aov-plot-area') ? el.parentElement : el;
                var next = anchor.nextElementSibling;
                if (next && next.classList.contains('aov-ribbon-view')) anchor = next;
                anchor.insertAdjacentElement('afterend', group);
            }
            buttons = [b];
        }
        var text = this._texts(buttons[0]);
        buttons.forEach(function(b) {
            b.textContent = text('show_intervals');
            self._nameControl(b, b.textContent);
            b.setAttribute('aria-pressed', String(!self._intervalsHidden[id]));
        });
    },
    // The switch button of the plot drawn in `el`: in its captioned figure,
    // else in the group after it (and after its ribbon switch).
    _ownIntervalButtons: function(el, sel) {
        if (!el) return [];
        var fig = el.closest('figure.captioned');
        if (fig) return Array.prototype.slice.call(fig.querySelectorAll(sel));
        var next = el.parentElement && el.parentElement.classList.contains('aov-plot-area') ? el.parentElement : el;
        for (var i = 0; i < 2 && next; i++) {
            next = next.nextElementSibling;
            if (next && next.classList.contains('aov-intervals')) return Array.prototype.slice.call(next.querySelectorAll(sel));
            if (!next || !next.classList.contains('aov-ribbon-view')) break;
        }
        return [];
    },

    // The switch buttons (`sel`) of the plot drawn in `el`: those in its
    // captioned figure, else those in the group right after it.
    _ownRibbonButtons: function(el, sel) {
        if (!el) return [];
        var fig = el.closest('figure.captioned');
        if (fig) return Array.prototype.slice.call(fig.querySelectorAll(sel));
        var host = el.parentElement && el.parentElement.classList.contains('aov-plot-area') ? el.parentElement : el;
        var next = host.nextElementSibling;
        return next && next.classList.contains('aov-ribbon-view') ?
            Array.prototype.slice.call(next.querySelectorAll(sel)) : [];
    },

    // --- Polygon winding (geometry loaded from a URL) ---
    // d3-geo reads a counter-clockwise exterior ring (RFC 7946's winding) as
    // the whole globe minus the polygon, so such a map fills the projection
    // in one colour. AoV draws each polygon as the smaller region its rings
    // enclose: an exterior ring covering more than a hemisphere is reversed,
    // and so is a hole that does not. Julia rewinds inline geometry when it
    // lowers a geoshape; a URL is fetched here, so every plot's loader
    // rewinds the GeoJSON it reads. LOCKSTEP: `_rewind_geojson!` and
    // `_ring_area` in src/analysis_to_vl.jl (snag `a-choropleth-of-89e8fdc1`).

    // d3-geo's area of a polygon with this one ring, in steradians (0 to 4π).
    _ringArea: function(ring) {
        var rad = Math.PI / 180, n = ring.length - 1, p = ring[0];
        var l0 = p[0] * rad, f = p[1] * rad / 2 + Math.PI / 4;
        var c0 = Math.cos(f), s0 = Math.sin(f), sum = 0;
        for (var i = 1; i <= n; i++) {
            p = i < n ? ring[i] : ring[0];
            var l = p[0] * rad, d = l - l0, sd = d >= 0 ? 1 : -1;
            f = p[1] * rad / 2 + Math.PI / 4;
            var c = Math.cos(f), s = Math.sin(f), k = s0 * s;
            sum += Math.atan2(k * sd * Math.sin(sd * d), c0 * c + k * Math.cos(sd * d));
            l0 = l; c0 = c; s0 = s;
        }
        return 2 * (sum < 0 ? 2 * Math.PI + sum : sum);
    },
    // Rewinds a parsed GeoJSON object in place; returns whether a ring changed.
    _rewindGeoJSON: function(x) {
        var self = this, any = function(xs, f) {
            return Array.isArray(xs) && xs.reduce(function(ch, e, i) { return f(e, i) || ch; }, false);
        };
        if (Array.isArray(x)) return any(x, function(e) { return self._rewindGeoJSON(e); });
        if (!x || typeof x !== 'object') return false;
        var polygon = function(rings) {
            return any(rings, function(ring, i) {
                if (!Array.isArray(ring) || ring.length < 4) return false;
                // The exterior ring (the first) must cover less than a hemisphere, a hole more.
                if ((self._ringArea(ring) > 2 * Math.PI) !== (i === 0)) return false;
                ring.reverse();
                return true;
            });
        };
        switch (x.type) {
            case 'FeatureCollection': return self._rewindGeoJSON(x.features);
            case 'Feature': return self._rewindGeoJSON(x.geometry);
            case 'GeometryCollection': return self._rewindGeoJSON(x.geometries);
            case 'Polygon': return polygon(x.coordinates);
            case 'MultiPolygon': return any(x.coordinates, function(rings) { return polygon(rings); });
            default: return false;
        }
    },
    // What a data URL's load returned, with any GeoJSON polygons rewound: a
    // JSON dataset arrives parsed (`_asResponse`), a file read or another
    // format as text. Text with no polygon type, and text that is not JSON (a
    // CSV, say), comes back as it was, for Vega to read in the dataset's own
    // format.
    _rewindLoaded: function(loaded) {
        if (loaded && typeof loaded === 'object') { this._rewindGeoJSON(loaded); return loaded; }
        if (typeof loaded !== 'string' || !/"(Multi)?Polygon"/.test(loaded)) return loaded;
        var obj;
        try { obj = JSON.parse(loaded); } catch (e) { return loaded; }
        return this._rewindGeoJSON(obj) ? JSON.stringify(obj) : loaded;
    },
    // The embed options with a loader that rewinds what it loads: the page's
    // own loader (a Vega loader, or loader options) or Vega's default. A data
    // URL a saved card carries (`_preload`) is answered from the card itself.
    //
    // One load per address and page (snag `geoshape-url-par-afecfe2d`). An
    // address names one set of rows or one geometry (aov-use §2a), so every
    // layer and figure that names it, and every re-embed of a plot, shares
    // the first load's fetch, parse and rewind. Before, each view's dataset
    // fetched it again: the HTTP cache, when it had the file, saved only the
    // transfer, and each copy was parsed twice and rewound (three choropleths
    // of three layers on a 1.5 MB boundary file: 6 loads to draw them, 8
    // after one switch of the map shown, 0.25 s of parsing and rewinding).
    // A failed load is forgotten, so the next embed asks again. A page's own
    // loader without `sanitize` loads each time, as before: there is no
    // address to share by.
    _loads: {},
    _withGeoLoader: function(opts) {
        var self = this, given = opts.loader;
        var base = given && typeof given.load === 'function' ? given : vega.loader(given);
        var loader = Object.create(base);
        loader.load = function(uri, options) {
            var that = this, response = (options && options.response) || 'text';
            var load = function() {
                var loading = Object.prototype.hasOwnProperty.call(self._preloaded, uri) ?
                    Promise.resolve(self._preloaded[uri]) : base.load.call(that, uri, options);
                return loading.then(function(loaded) { return self._rewindLoaded(self._asResponse(loaded, response)); });
            };
            if (typeof base.sanitize !== 'function') return load();
            return Promise.resolve(base.sanitize(uri, options)).then(function(address) {
                var key = response + ' ' + address.href;
                var entry = self._loads[key];
                if (!entry) {
                    entry = self._loads[key] = load();
                    entry.catch(function() { if (self._loads[key] === entry) delete self._loads[key]; });
                }
                // Each view takes its copy in a task of its own, as each took
                // its own load's answer before: handed over in one go, every
                // view waiting on the address would draw in one long task
                // (0.6-0.7 s for the three maps above, against 0.5 s each).
                return entry.then(function(loaded) {
                    return new Promise(function(resolve) {
                        setTimeout(function() { resolve(self._loadedCopy(loaded)); }, 0);
                    });
                });
            });
        };
        return Object.assign({}, opts, {loader: loader});
    },
    // The text a load answered for a dataset Vega reads as JSON, parsed here
    // once. Vega asks for `response: 'json'`, but its loader passes `http`
    // only, not `response`, to the fetch, so a fetched file arrives as text
    // too, as a saved card's does; before, the rewind parsed that text and
    // Vega parsed it again, in every view. Text that is not JSON stays text,
    // for Vega to report as it did.
    _asResponse: function(loaded, response) {
        if (response !== 'json' || typeof loaded !== 'string') return loaded;
        try { return JSON.parse(loaded); } catch (e) { return loaded; }
    },
    // Each load's own copy of what its address answered. Vega writes into
    // the objects of a dataset (each tuple's id, the fields a transform
    // computes), so two views, or two datasets of one view, must not hold
    // the same objects: every object and array is new, except a GeoJSON
    // geometry's `coordinates`, the bulk of a boundary file, which Vega and
    // d3-geo only read and the load rewound once before any copy. Text (a
    // CSV) and binary data are read whole, never written, and pass as they
    // are. On the 1.5 MB file above, a copy takes about 1 ms in Chrome where
    // each load's two parses and rewind took about 30 ms.
    _loadedCopy: function(x) {
        if (Array.isArray(x)) {
            var a = new Array(x.length);
            for (var i = 0; i < x.length; i++) a[i] = this._loadedCopy(x[i]);
            return a;
        }
        if (!x || typeof x !== 'object' || Object.getPrototypeOf(x) !== Object.prototype) return x;
        var out = {}, keys = Object.keys(x), geometry = typeof x.type === 'string';
        for (var j = 0; j < keys.length; j++) {
            var k = keys[j], v = x[k];
            out[k] = geometry && k === 'coordinates' && Array.isArray(v) ? v : this._loadedCopy(v);
        }
        return out;
    },

    // Data URL → the text it answered, for a page with no server to ask: a
    // "⬇ HTML" card writes the files its plot loads (a `by_url` table, a
    // `geoshape(url)` geometry) into one `AoV._preload({...})` call.
    _preloaded: {},
    _preload: function(texts) {
        Object.assign(this._preloaded, texts);
    },
    // The data URLs a spec loads: every `data` object naming a `url`,
    // including a geoshape lookup's `from.data`.
    _dataUrls: function(spec) {
        var urls = [];
        (function walk(x) {
            if (Array.isArray(x)) { x.forEach(walk); return; }
            if (!x || typeof x !== 'object') return;
            Object.keys(x).forEach(function(k) {
                var v = x[k];
                if (k === 'data' && v && typeof v.url === 'string' && urls.indexOf(v.url) === -1) urls.push(v.url);
                walk(v);
            });
        })(spec);
        return urls;
    },
    // The `<script>` a saved card carries for its plot's data URLs: each
    // file's text, from this page's preload when it has one (a card saved
    // from a saved card), else fetched as the plot loaded it.
    _preloadScript: function(id) {
        var self = this, cur = self._cur[id];
        var urls = cur ? self._dataUrls(cur.spec) : [];
        // A plot that follows a click selection opens at the keys it shows,
        // and carries their rows when they come from a per-key address.
        var f = self._follow(id), seed = '';
        if (f) {
            var keys = self.selected(f.group);
            (f.keyed || []).forEach(function(e) {
                keys.forEach(function(k) {
                    var address = e.url.split('{' + f.field + '}').join(encodeURIComponent(k));
                    if (urls.indexOf(address) === -1) urls.push(address);
                });
            });
            var g = JSON.stringify(f.group);
            seed = 'AoV._selections[' + g + '] = AoV._selections[' + g + '] || ' +
                JSON.stringify({keys: keys, source: null}) + ';';
        }
        if (!urls.length && !seed) return Promise.resolve('');
        return Promise.all(urls.map(function(url) {
            if (Object.prototype.hasOwnProperty.call(self._preloaded, url)) return self._preloaded[url];
            return fetch(url).then(function(r) {
                if (!r.ok) throw new Error('AoV.downloadPlotHtml: ' + url + ' answered HTTP ' + r.status);
                return r.text();
            });
        })).then(function(texts) {
            var map = {};
            urls.forEach(function(url, i) { map[url] = texts[i]; });
            var body = (urls.length ? 'AoV._preload(' + JSON.stringify(map) + ');' : '') + seed;
            // The same closing-tag rule as `_inlineVendored`.
            return '<script>' + body.replace(/<\/(?=(?:script|style|head|body|html)\b)/gi, '<\\/') + '<\/script>';
        });
    },

    // A plot whose element leaves the document is disposed. One
    // MutationObserver (installed on the first embed) sweeps the registry
    // after any batch of DOM removals. Its callback runs at the next
    // microtask checkpoint, so a node removed and re-inserted synchronously
    // stays live; it compares element identity, so a same-id re-render
    // already embedded into its new element is untouched.
    // The element a new embed of plot `id` draws into. An id names one
    // element, except while an htmx 2 swap runs: htmx runs a swapped
    // fragment's scripts as it inserts them, before it removes what they
    // replace, and HTMXObjects keeps the parts a running read sent ahead
    // above its finished answer until that swap has ended. For that moment
    // the old figure and the new one share the id, and getElementById names
    // the old one whenever it comes first (sent-ahead parts do). An embed
    // the old element then owned was disposed with it when it left the page
    // (_sweepDetached): no switch, no fit, no view. So an embed called from
    // an inline script (to_node's sits beside its plot) takes the element
    // nearest that script; any other call takes _elOf(id).
    _plotElement: function(id) {
        var script = document.currentScript;
        if (script && script.parentNode && typeof CSS !== 'undefined' && CSS.escape) {
            var sel = '#' + CSS.escape(id);
            for (var n = script.parentNode; n && n.querySelector; n = n.parentNode) {
                var hit = n.querySelector(sel);
                if (hit) return hit;
            }
        }
        return this._elOf(id);
    },
    // The element plot `id` lives in: the one its last embed took while that
    // is still in the page, else the one the id names. Sizing, observers and
    // exports read it, so they follow the embed's own element (_plotElement).
    _elOf: function(id) {
        var el = this._els[id];
        return el && el.isConnected ? el : document.getElementById(id);
    },
    _sweepDetached: function() {
        var self = this;
        Object.keys(self._els).forEach(function(id) {
            // A figure waiting to take this plot's drawing over goes first:
            // the swap that brought it has ended (_adoptAfterSwap).
            if (self._adopting[id]) self._settleAdoption(id);
            var el = self._els[id];
            if (el && !el.isConnected) self.dispose(id);
        });
        self._sweepCells();
    },
    _watchRemovals: function() {
        if (this._removalObserver || typeof MutationObserver === 'undefined' || !document.documentElement) return;
        var self = this;
        this._removalObserver = new MutationObserver(function(records) {
            for (var i = 0; i < records.length; i++) {
                if (records[i].removedNodes.length) { self._sweepDetached(); return; }
            }
        });
        this._removalObserver.observe(document.documentElement, {childList: true, subtree: true});
    },

    // The element styles a single `width: "container"` view needs, written at
    // each embed and again after an htmx settle (_restoreSettled).
    // - Its width: Vega-Lite sizes the view from the embed element's own
    //   width, and vega-embed makes that element display:inline-block, which
    //   shrink-wraps its (not yet rendered) content: unless a page stylesheet
    //   happens to widen it, the container measures 0 and the plot renders
    //   0px wide. Sized here, where the runtime runs, single-view plots fill
    //   their container on any page (vega_head pages, to_html files,
    //   runtime-only docs embeds).
    // - Its cap: width:"container" has no max, so the element itself is
    //   bounded and the plot fills min(container, cap). (JS-sized
    //   layered/faceted specs are capped through the sizing budget in
    //   _applyResponsiveWidth instead.)
    _styleElement: function(el, spec) {
        if (!spec) return;
        if (spec.width === 'container' && el) el.style.width = '100%';
        var cap = (spec._aov && spec._aov.maxWidth) || (window.AoV && window.AoV.maxWidth);
        if (cap !== undefined && cap !== null && isFinite(cap) && spec.width === 'container' && el) {
            el.style.maxWidth = cap + 'px';
        }
    },

    // The drawing keeps the size Vega draws it at. A page rule that limits a
    // canvas or svg box (`.card canvas { max-width: 100% }`, or a CSS reset's
    // `canvas, svg { max-width: 100% }`) outranks the width Vega writes on
    // its drawing: the box stops at the frame, Vega still draws the whole
    // figure into it, squeezed, and the fit (_fitCorrection, _rowChanged),
    // which measures that box, finds nothing to narrow (snag
    // render-portfolio-7f2798e5: a 478 px figure squeezed into a 455 px box).
    // Limits written on the drawing itself outrank every page rule that is
    // not `!important`, so the figure is fitted to its frame, or scrolls in
    // it (.aov-plot-area) where it cannot fit, as on any other page. Written
    // at each embed, on the drawing vega-embed has just made.
    _keepDrawingSize: function(el) {
        var drawing = el && el.querySelector('canvas.marks, svg.marks');
        if (!drawing) return;
        drawing.style.maxWidth = 'none';
        drawing.style.maxHeight = 'none';
    },

    // An htmx swap that brings a plot element in under the id of one it
    // replaces settles it: the swap gives the new element the old one's
    // `class` and `style`, and the settle, about 20 ms later, puts the served
    // values back (htmx.config.attributesToSettle). The plot's script runs
    // in between, so whatever its embed wrote there first is reverted:
    // vega-embed's `vega-embed` and `has-actions` classes (its stylesheet
    // makes the element the positioned box the reset control hangs from, and
    // lays out the actions menu) and the runtime's width and cap
    // (_styleElement). Each plot the settle covered gets them back, so a
    // swapped-in figure matches a freshly loaded one (snag
    // map-reset-button-4351fbe6: on every RegionExplorer drill-down the
    // reset button hung from the map column, over the caption). One listener
    // per page; it holds no view (R3).
    _watchSettles: function() {
        if (this._settleListener || typeof document === 'undefined') return;
        var self = this;
        this._settleListener = function(event) { self._restoreSettled(event.target); };
        document.addEventListener('htmx:afterSettle', this._settleListener);
    },
    _restoreSettled: function(root) {
        var self = this;
        if (!root || typeof root.contains !== 'function') return;
        Object.keys(self._els).forEach(function(id) {
            var el = self._els[id];
            if (!el || !root.contains(el)) return;
            // vega-embed's classes, once it has drawn into the element (an
            // embed yet to draw adds them itself): `has-actions` goes with the
            // chart wrapper it makes for an actions menu.
            var wrapper = false, drawing = false;
            Array.prototype.forEach.call(el.children, function(c) {
                if (c.classList.contains('chart-wrapper')) wrapper = true;
                if (c.classList.contains('marks')) drawing = true;
            });
            if (wrapper || drawing) {
                el.classList.add('vega-embed');
                if (wrapper) el.classList.add('has-actions');
            }
            self._styleElement(el, self._origSpecs[id]);
            if (el.querySelector('.aov-zoom-reset')) self._positionedBox(el);
        });
    },

    // The primitive units of a spec, each with the data and encoding it
    // inherits from its ancestors and its colour-legend scope. Vega-Lite merges
    // the legends of a shared colour scale whatever fields its units colour
    // by; an independent colour scale or legend gives each child its own.
    _legendUnits: function(spec) {
        var units = [], scopes = 1;
        function independent(node) {
            var r = node.resolve || {};
            return ['scale', 'legend'].some(function(k) { return !!r[k] && r[k].color === 'independent'; });
        }
        function visit(node, data, encoding, scope) {
            if (!node) return;
            data = node.data || data;
            encoding = Object.assign({}, encoding, node.encoding || {});
            var children = node.spec ? [node.spec] : [];
            ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(k) {
                children = children.concat(node[k] || []);
            });
            var split = independent(node);
            if (children.length) children.forEach(function(c) { visit(c, data, encoding, split ? ++scopes : scope); });
            else if (node.mark) units.push({unit:node, data:data, encoding:encoding, scope:scope});
        }
        visit(spec, null, {}, 1);
        return units;
    },
    // Undo what _refreshLegendSelections added to a spec's units.
    _stripLegendSelections: function(spec) {
        this._legendUnits(spec).forEach(function(info) {
            var u = info.unit, meta = u._aovLegend;
            if (!meta) return;
            if (u.params) {
                u.params = u.params.filter(function(p) { return meta.params.indexOf(p.name) === -1; });
                if (!u.params.length) delete u.params;
            }
            if (meta.dimmed) {
                if (meta.opacity === null) delete u.encoding.opacity;
                else u.encoding.opacity = meta.opacity;
            }
            if (meta.domain && u.encoding.color && u.encoding.color.scale &&
                JSON.stringify(u.encoding.color.scale.domain) === JSON.stringify(meta.domain)) {
                delete u.encoding.color.scale.domain;
                if (!Object.keys(u.encoding.color.scale).length) delete u.encoding.color.scale;
            }
            if (meta.filtered) {
                if (meta.transform.length) u.transform = meta.transform;
                else delete u.transform;
            }
            delete u._aovLegend;
        });
    },
    // Refresh ONLY AoV-generated legend selections after channel remapping.
    // Units may have been cloned by ribbon reconstruction or facet/concat
    // lowering. Restore their recorded opacity/filter before electing one
    // owner per colour legend; explicit user params and encodings survive
    // unchanged. Mirrors `_add_auto_legend_interactivity!` (to_vegalite.jl).
    _markType: function(u) { return typeof u.mark === 'string' ? u.mark : u.mark.type; },
    _compositeUnit: function(u) {
        return ['boxplot', 'errorbar', 'errorband'].indexOf(this._markType(u)) !== -1;
    },
    // The categorical field a unit draws a colour legend for, or null.
    // Mirrors `_legend_color_field` (to_vegalite.jl).
    _legendField: function(info) {
        var c = info.encoding.color;
        if (this._compositeUnit(info.unit) || !c || !c.field ||
            ['nominal', 'ordinal'].indexOf(c.type) === -1 || c.legend === null || c.scale === null ||
            c.aggregate || c.bin || c.timeUnit) return null;
        return String(c.field);
    },
    // A spec's colour legends, in Vega-Lite's order: each one's scope, its
    // first unit, the fields its units colour by and the name of the
    // selection it binds. Vega-Lite names a merged legend after its first
    // field, so each legend's selection projects that field, owned by its
    // first unit. Mirrors `_add_auto_legend_interactivity!`.
    _legendGroups: function(units) {
        var self = this, legends = Object.create(null), order = [];
        units.forEach(function(info) {
            var f = self._legendField(info);
            if (f === null) return;
            var legend = legends[info.scope];
            if (!legend) { legend = legends[info.scope] = {scope:info.scope, owner:info.unit, fields:[]}; order.push(legend); }
            if (legend.fields.indexOf(f) === -1) legend.fields.push(f);
        });
        order.forEach(function(legend, i) { legend.name = i ? 'legend_selection_' + (i+1) : 'legend_selection'; });
        return order;
    },
    _refreshLegendSelections: function(spec) {
        var mode = spec._aov && spec._aov.legendInteraction;
        if (!mode) return;
        this._stripLegendSelections(spec);
        var self = this, units = this._legendUnits(spec);
        var legends = Object.create(null), order = [];
        var composite = function(u) { return self._compositeUnit(u); };
        var legendField = function(info) { return self._legendField(info); };
        this._legendGroups(units).forEach(function(legend) {
            legends[legend.scope] = legend;
            order.push(legend.scope);
        });
        function selName(s) { return legends[s].name; }
        // Clicked entries are stored under the legend's bound field; another
        // field of a merged legend uses Vega-Lite's own legend-entry test.
        function legendTest(s, tested) {
            var name = selName(s), bound = legends[s].fields[0];
            var valid = tested.map(function(f) { return 'isValid(datum[' + JSON.stringify(self._fieldName(f)) + '])'; });
            var selected = name + '[' + JSON.stringify(bound) + ']';
            return {or:[valid.length === 1 ? '!' + valid[0] : '!(' + valid.join(' || ') + ')'].concat(
                tested.map(function(f) {
                    return f === bound ? {param:name, empty:true} :
                        '!length(data(' + JSON.stringify(name + '_store') + ')) || (' + selected +
                        ' && indexof(' + selected + ', datum[' + JSON.stringify(self._fieldName(f)) + ']) >= 0)';
                }))};
        }
        function hasField(v, field) {
            return v && typeof v === 'object' && (v.field === field ||
                Object.keys(v).some(function(k) { return hasField(v[k], field); }));
        }
        units.forEach(function(info) {
            var u = info.unit;
            if (composite(u)) return;
            var rows = info.data && info.data.values || [];
            function carries(f) {
                return hasField(info.encoding, f) || rows.some(function(r) {
                    return Object.prototype.hasOwnProperty.call(r, self._fieldName(f));
                });
            }
            // A unit coloured by a legend's field answers to that field alone.
            var own = legendField(info);
            var tests = [];
            order.forEach(function(s) {
                var fields = legends[s].fields;
                var tested = info.scope === s && fields.indexOf(own) !== -1 ? [own] : fields.filter(carries);
                if (tested.length) tests.push({scope:s, fields:tested});
            });
            if (!tests.length) return;
            var enc = Object.assign({}, info.encoding);
            u.encoding = enc;
            var meta = {params:[], dimmed:false, filtered:false,
                opacity:enc.opacity === undefined ? null : enc.opacity,
                transform:[]};
            u._aovLegend = meta;
            var color = enc.color;
            if (mode === 'filter' && color && color.field && color.scale !== null &&
                !(color.scale && 'domain' in color.scale)) {
                var domain = [];
                units.forEach(function(peer) {
                    (peer.data && peer.data.values || []).forEach(function(row) {
                        var value = row[self._fieldName(color.field)];
                        if (value !== undefined && value !== null && domain.indexOf(value) === -1) domain.push(value);
                    });
                });
                if (domain.length) {
                    enc.color = Object.assign({}, color, {scale:Object.assign({}, color.scale, {domain:{unionWith:domain}})});
                    meta.domain = {unionWith:domain};
                }
            }
            tests.forEach(function(t) {
                if (legends[t.scope].owner !== u) return;
                var name = selName(t.scope);
                u.params = (u.params || []).concat([{name:name,
                    select:{type:'point', fields:[legends[t.scope].fields[0]]}, bind:'legend'}]);
                meta.params.push(name);
            });
            var predicate = {and:tests.map(function(t) { return legendTest(t.scope, t.fields); })};
            if (mode === 'filter') {
                meta.transform = u.transform || [];
                meta.filtered = true;
                u.transform = meta.transform.concat([{filter:predicate}]);
            } else {
                var base = enc.opacity === undefined ?
                    (typeof u.mark === 'object' && u.mark.opacity !== undefined ? u.mark.opacity : 1) :
                    enc.opacity && enc.opacity.value;
                if (typeof base === 'number' && !(enc.opacity && enc.opacity.condition)) {
                    meta.dimmed = true;
                    enc.opacity = {condition:{test:predicate, value:base}, value:0.15*base};
                }
            }
        });
    },

    // A report opts in at both ends. Values travel as JSON scalars so a
    // string such as "1" never selects the numeric option 1. Only seed a
    // fresh embed: a subsequent redraw uses the reader's more recent inputs.
    _sharedKey: function(share, name) {
        return 'aov.' + share.scope + '.' + name;
    },
    _sharedInputs: function(spec) {
        var share = spec._aov && spec._aov.shareParams;
        if (!share) return;
        var self = this, query = new URLSearchParams(location.search), inputs = Object.create(null);
        spec.params.forEach(function(p) {
            if (!share.names.includes(p.name)) return;
            var values = query.getAll(self._sharedKey(share, p.name));
            if (values.length !== 1) return;
            var value;
            try { value = JSON.parse(values[0]); } catch (e) { return; }
            if (p.bind.options.includes(value)) inputs[p.name] = value;
        });
        return inputs;
    },
    // Update the actual link, including for copy and open-in-new-tab. Match
    // the resolved local page, retaining the author's relative path, other
    // query fields and fragment. Disposal removes this plot's keys only.
    _writeSharedLinks: function(share, values) {
        var self = this, pages = new Set();
        share.links.forEach(function(path) {
            var page = new URL(path, document.baseURI);
            if (page.protocol === location.protocol && page.host === location.host &&
                /^(file|https?):$/.test(page.protocol)) pages.add(page.pathname);
        });
        if (!pages.size) return;
        document.querySelectorAll('a[href]:not([download])').forEach(function(a) {
            if (a.protocol !== location.protocol || a.host !== location.host || !pages.has(a.pathname)) return;
            var url = new URL(a.href);
            share.names.forEach(function(name) {
                var key = self._sharedKey(share, name);
                if (values) url.searchParams.set(key, JSON.stringify(values[name]));
                else url.searchParams.delete(key);
            });
            var path = a.getAttribute('href').split(/[?#]/)[0];
            a.setAttribute('href', path + url.search + url.hash);
        });
    },
    _shareBoundInputs: function(id, cur) {
        var self = this, share = cur.spec._aov && cur.spec._aov.shareParams;
        if (!share || !share.links.length) return;
        // Even a viewport plot can forward a choice before its first draw.
        var values = Object.create(null);
        cur.spec.params.forEach(function(p) {
            if (share.names.includes(p.name))
                values[p.name] = cur.inputs[p.name] === undefined ? p.value : cur.inputs[p.name];
        });
        self._writeSharedLinks(share, values);
        cur.unshare = function() { self._writeSharedLinks(share); };
        cur.watchShared = function(view) {
            share.names.forEach(function(name) {
                view.addSignalListener(name, function(n, value) {
                    if (self.views[id] !== view || self._cur[id] !== cur) return;
                    values[n] = value;
                    self._writeSharedLinks(share, values);
                });
            });
        };
    },

    // Keep scalar Vega-Lite inputs for this spec only. Selection stores and
    // zoom have their own viewport policy. Don't capture rows or layout.
    _boundInputNames: function(spec) {
        var names = new Set();
        if (Array.isArray(spec.params)) spec.params.forEach(function(p) {
            if (p.bind && p.bind.input && !p.select && p.expr === undefined) names.add(p.name);
        });
        return names;
    },
    _saveBoundInputs: function(cur, view) {
        var names = this._boundInputNames(cur.spec);
        if (!names.size) return;
        cur.inputs = view.getState({data: vega.falsy, recurse: false, signals: function(name, op) {
            var v = op.value;
            return names.has(name) && (v === null || typeof v === 'string' ||
                typeof v === 'boolean' || Number.isFinite(v));
        }}).signals;
    },
    // History traversal can restore form values without firing input or
    // change. Wait until traversal finishes, including a pending first draw.
    // Look up live views then so the page listener never retains a drawing.
    _watchInputHistory: function() {
        if (this._inputHistory) return;
        var self = this;
        this._inputHistory = function(event) {
            var perf = window.performance;
            var nav = perf && perf.getEntriesByType && perf.getEntriesByType('navigation')[0];
            if (!event.persisted && (!nav || nav.type !== 'back_forward')) return;
            setTimeout(function() {
                Object.keys(self._cur).forEach(function(id) {
                    var cur = self._cur[id], job = self._renderJobs[id];
                    if (!Array.isArray(cur.spec.params)) return;
                    var ready = job ? job.promise : Promise.resolve();
                    ready.then(function() {
                        if (self._cur[id] === cur && self.views[id])
                            return self._restoreBoundInputs(cur.spec, self.views[id]);
                    }).catch(function(err) { console.error('[' + id + ']', err); });
                });
            }, 0);
        };
        window.addEventListener('pageshow', this._inputHistory);
    },
    _restoreBoundInputs: function(spec, view) {
        var names = this._boundInputNames(spec), changed = false;
        if (!names.size) return;
        // Vega 6 keeps the elements it created on each binding. This also
        // identifies external controls without matching names across plots.
        // Index the original options to retain numbers and booleans.
        view._bind.forEach(function(binding) {
            var p = binding.param, controls = binding.state && binding.state.elements;
            if (!names.has(p.signal) || !controls || !controls.length) return;
            var input = controls[0], current = view.signal(p.signal), value;
            if (!input.isConnected) return;
            if (p.input === 'select') value = p.options[input.selectedIndex];
            else if (p.input === 'radio') {
                var index = controls.findIndex(function(c) { return c.checked; });
                value = p.options[index];
            } else if (p.input === 'checkbox') value = input.checked;
            else if (p.input === 'range') value = input.valueAsNumber;
            else if (input.value !== (current == null ? '' : String(current))) value = input.value;
            if (value === undefined || value === current) return;
            view.signal(p.signal, value);
            changed = true;
        });
        // One evaluation updates marks, slider readouts and shared links.
        if (changed) return view.runAsync();
    },
    // Seed the drawing's private copy before Vega creates the controls and
    // evaluates filters. Keep the authored defaults for a fresh embed.
    _seedBoundInputs: function(s, inputs, el) {
        if (!inputs) return;
        var focus, active = document.activeElement;
        (s.params || []).forEach(function(p) {
            if (!Object.prototype.hasOwnProperty.call(inputs, p.name)) return;
            p.value = inputs[p.name];
            if (!active || active.name !== p.name || !active.closest('.vega-bind')) return;
            var host = p.bind.element ? document.querySelector(p.bind.element) : el;
            if (host && host.contains(active)) focus = {host: host, name: p.name};
        });
        return focus;
    },
    _restoreInputFocus: function(focus) {
        // Never move focus away from a control the reader reached while drawing.
        if (!focus || document.activeElement !== document.body) return;
        var controls = focus.host.querySelectorAll('.vega-bind [name]');
        for (var i = 0; i < controls.length; i++) {
            var c = controls[i];
            if (c.name === focus.name && (c.type !== 'radio' || c.checked)) {
                c.focus({preventScroll: true});
                return;
            }
        }
    },

    // `keepData` retains rows added via updateData/appendData on re-embed.
    // `into` is the element to draw in, for an embed that no inline script
    // calls (a figure that waited for its swap to end); else _plotElement.
    _scheduleRender: function(id, draw) {
        var self = this, job = self._renderJobs[id];
        if (job) {
            job.next = draw;
            return job.promise;
        }
        job = {next: draw};
        job.promise = new Promise(function(resolve, reject) { job.resolve = resolve; job.reject = reject; });
        self._renderJobs[id] = job;
        var advance = function() {
            var next = job.next;
            job.next = null;
            var result;
            try { result = next(); } catch (err) { result = Promise.reject(err); }
            Promise.resolve(result).then(function(value) {
                if (job.next) return advance();
                delete self._renderJobs[id];
                job.resolve(value);
            }, function(err) {
                delete self._renderJobs[id];
                job.reject(err);
            });
        };
        advance();
        return job.promise;
    },
    _renderError: function(id, el, tok, err) {
        (this._console || console).error.call(console, '[' + id + ']', err);
        if (!el) return;
        // A stale failure remains observable but cannot overwrite a newer
        // plot, or put a removed figure back into the page.
        if (this._embedTok[id] === tok && this._els[id] === el && el.isConnected) {
            var notice = el.querySelector('.aov-render-error') || document.createElement('p');
            notice.className = 'aov-render-error';
            notice.setAttribute('role', 'alert');
            notice.style.whiteSpace = 'pre-wrap';
            notice.style.overflowWrap = 'anywhere';
            notice.textContent = this._texts(el)('render_error') + ': ' + (err && err.message || String(err));
            if (!notice.parentNode) el.appendChild(notice);
        }
        el.dispatchEvent(new CustomEvent('aov:error', {bubbles: true, detail: {id: id, error: err}}));
    },
    // `state` (`_viewportState`): the zoom and selections the first drawing takes.
    _embed: function(id, spec, opts, keepData, into, state) {
        try { return this._prepareEmbed(id, spec, opts, keepData, into, state); }
        catch (err) {
            this._renderError(id, into || this._plotElement(id), this._embedTok[id], err);
            return Promise.resolve();
        }
    },
    _prepareEmbed: function(id, spec, opts, keepData, into, state) {
        opts = this._withDefaultActions(opts);
        var self = this;
        self._watchRemovals();
        self._watchSettles();
        self._watchTheme();
        self._watchLinks();
        self._watchBound();
        if (Array.isArray(spec.params)) self._watchInputHistory();
        // Live state (rows added via updateData/appendData, onSignal listeners) belongs
        // to the plot element: a new element with this ID (e.g. after an HTMX swap)
        // starts fresh, a new spec for the same element keeps the listeners.
        // Same element: the one the last embed recorded — which also covers
        // a re-embed issued while the previous one is still in flight (no
        // view registered yet), e.g. the two remaps of one picker change.
        var prev = self.views[id], el = into || self._plotElement(id);
        var sameEl = el && (self._els[id] === el || (prev && el.contains(prev.container())));
        if (!sameEl) {
            // A hover on the replaced element ends (its link group hears the
            // key go), and a highlight set on it does not carry over.
            self._touchReset(id);
            self._hoverEnd(id, null);
            delete self._highlights[id];
            delete self._signals[id];
            delete self._liveRows[id];
            delete self._droppedLegends[id];
            delete self._mappings[id];
            self._frameStop(id);
            delete self._frames[id];
            delete self._mapZooms[id];
            delete self._keyedShown[id];
            delete self._dataLinks[id];
        } else if (!keepData) {
            delete self._liveRows[id];
            delete self._keyedShown[id];
        }
        // A new spec is sized afresh, on a new element or the same one (a
        // picker remap, a structural update_spec, a legend restore). The fit
        // correction the previous spec earned narrowed it for that spec's
        // chrome, and its sizing regime (budget, shape, columns, facet
        // fields) is usually this spec's too: kept, it sized a plot that
        // gained a legend or wider axis labels for the old chrome, and
        // _fitCorrection then declined to correct the regime again, so the
        // legend lay past the frame. Resize and correction re-embeds go
        // through doEmbed, not here, and keep it.
        if (self._corrections) delete self._corrections[id];
        if (self._correctedRegime) delete self._correctedRegime[id];
        delete self._legendFits[id];
        delete self._fitRemedies[id];
        delete self._dataAspects[id];
        delete self._bandFloors[id];
        delete self._swapPlans[id];
        // The element this plot lives in (disposeWithin matches on it) and
        // this embed's ownership token: resize/fit re-embeds scheduled by an
        // earlier embed of the id check it and do nothing once superseded.
        var tok = {};
        self._els[id] = el;
        self._embedTok[id] = tok;
        // Remember the embed options so the restore re-embed below (and any
        // legend-restore re-embed from appendData/updateData) can preserve
        // them (e.g. actions:false) instead of falling back to defaults.
        self._embedOpts[id] = opts;
        // GeoJSON a data URL returns is rewound before Vega reads it, in the
        // view and in the frame player's headless one.
        opts = self._withGeoLoader(opts);
        // Store original spec for re-embed on resize and remapEncoding
        var origSpec = self._cloneSpec(spec, true);
        self._refreshLegendSelections(origSpec);
        spec = origSpec;
        self._broadcastCrossSource(origSpec);
        self._origSpecs[id] = origSpec;
        // Held by reference so an in-place data swap (updateSpec) reaches
        // the resize/fit re-embeds this embed schedules.
        if (self._cur[id] && self._cur[id].unshare) self._cur[id].unshare();
        var cur = self._cur[id] = {spec: origSpec, inputs: self._sharedInputs(origSpec), state: state || null};
        // A linked plot that appears while its group shows a key (a fragment
        // swapped in under a hovered table row) shows it too.
        if (!sameEl) self._joinLinkState(id);
        // config(frame=…): the player and its controls, and the scale domains
        // every frame shares, computed once per spec before the first embed.
        var framePlan = self._frameSetup(id, el, origSpec, opts);
        self._ribbonViewControls(id, el);
        self._intervalControls(id, el, origSpec);

        self._styleElement(el, spec);

        var slot, drawn = false;
        // `budget` (the correction re-embed only) pins the sizing budget.
        var doEmbed = function(budget) {
            return self._scheduleRender(id, function() {
                if (self._embedTok[id] !== tok || (slot && !slot.near)) return;
                var done;
                try { done = framePlan ? framePlan.then(function(plan) { return embedNow(budget, plan); }) : embedNow(budget, null); }
                catch (err) { self._renderError(id, el, tok, err); return; }
                return Promise.resolve(done).catch(function(err) { self._renderError(id, el, tok, err); });
            });
        };
        // The spec and embed options of a drawing of the current spec at
        // `budget`, in the colours of the plot element, or of `look`: the
        // light stand-in a light image of a plot on a dark page takes its
        // colours from (_lightImageURL). A drawing for `look` leaves the
        // plot's sizing record and its theme key as they were.
        var build = function(budget, plan, look) {
            var widths = self._computedWidths || {}, sized = widths[id], unmeasured = self._unmeasured[id];
            var s = self._withDescription(el, self._bindDodge(self._keptNice(self._capTicks(id, self._withSelected(id, self._withSelect(id, self._withHighlight(id, self._withIntervals(id, self._applyResponsiveWidth(id, self._cloneSpec(cur.spec, false), budget)))))))));
            self._distinctTooltips(s);
            if (look) {
                if (sized === undefined) delete widths[id]; else widths[id] = sized;
                if (unmeasured === undefined) delete self._unmeasured[id]; else self._unmeasured[id] = unmeasured;
            }
            return {spec: s, opts: self._withFrame(id, self._themedOpts(id, s, opts, look), plan)};
        };
        var embedNow = function(budget, plan) {
            // Superseded by a newer embed of this id, or disposed: a resize or
            // fit re-embed scheduled earlier must not resurrect the old spec.
            if (self._embedTok[id] !== tok) return Promise.resolve();
            // Host theme, read now: a theme change re-runs this embed.
            var built = build(budget, plan, null), s = built.spec, embedOpts = built.opts;
            // The same drawing in other colours, for the image download,
            // with the shown drawing's padding (a light page's image is the
            // shown view's own).
            var again = function(look) {
                var drawing = build(budget, plan, look);
                self._captionedPadding(el, drawing.spec, drawing.opts);
                return drawing;
            };
            var fonts = self._fontsPending((s.config && s.config.font) || (embedOpts.config && embedOpts.config.font));
            // Per-panel axis titles (src/panel_labels.jl): the tooltip names
            // each panel's title, through a handler vega-embed installs
            // before the view first draws (setting one later resets the
            // renderer). Other plots embed as before, in the same tick.
            var labels = self._panelLabelsOf(s);
            var draw = !labels ? function() { return render(s, embedOpts, again); } : function() {
                return self._tooltipHandler(embedOpts.tooltip).then(function(base) {
                    return render(s, base ? Object.assign({}, embedOpts, {tooltip: self._panelTooltip(base, labels)}) : embedOpts, again);
                });
            };
            return fonts ? fonts.then(draw) : draw();
        };
        var render = function(s, embedOpts, again) {
            // Superseded while its font loaded.
            if (self._embedTok[id] !== tok || (slot && !slot.near)) return Promise.resolve();
            // Measured in the loaded font.
            self._captionedPadding(el, s, embedOpts);
            // Replace (not leak) the previous view
            if (drawn && self._results[id]) {
                if (slot) slot.state = self._viewportState(self._results[id]);
                self._saveBoundInputs(cur, self._results[id].view);
            }
            var focus = self._seedBoundInputs(s, cur.inputs, el);
            self._finalizeView(id);
            // Only the latest embed registers its view; one that resolves after
            // a newer embed (or a dispose) started is finalized instead.
            var gen = self._gens[id] = ++self._genSeq;
            // Tag VL warnings/errors with the plot ID for easier debugging
            self._tagConsole();
            self._inFlight[id] = (self._inFlight[id] || 0) + 1;
            var settled = false;
            var settle = function() {
                if (settled) return;
                settled = true;
                if (--self._inFlight[id] <= 0) delete self._inFlight[id];
            };
            // By selector, as pages and test harnesses that wrap vegaEmbed
            // expect. vega-embed resolves it only after its own awaits, by
            // which time a swap that briefly gave two elements this id
            // (_plotElement) has removed the old one.
            var embedded;
            try { embedded = vegaEmbed('#' + id, s, self._withViewLog(id, self._withLiveRows(id, embedOpts, gen, s))); }
            catch (err) { settle(); throw err; }
            var state = slot && slot.state || cur.state;
            if (state) {
                embedded = Promise.resolve(embedded).then(function(result) {
                    if (self._gens[id] !== gen || self._embedTok[id] !== tok) return result;
                    var view = result.view;
                    // Replay before installing listeners. Restoring a legend
                    // after _legendZoomWatch would clear the reader's zoom.
                    return Promise.resolve().then(function() {
                        view.setState(state);
                        return view.runAsync();
                    }).then(function() {
                        self._carrySignals(view, result.vgSpec, state);
                        return view.runAsync();
                    }).then(function() { return result; }, function(err) { result.finalize(); throw err; });
                });
            }
            return Promise.resolve(embedded).then(function(result) {
                if (self._gens[id] !== gen || self._embedTok[id] !== tok) {
                    result.finalize();
                    settle();
                    // Disposed while in flight, and no newer embed owns the
                    // element: this embed's drawing stays, so release it as
                    // dispose does. A newer embed of the element redraws it.
                    if (self._els[id] !== el) self._releaseDrawing(id, el);
                    else if (slot && !slot.near) self._clearViewport(el);
                    return result;
                }
                self._results[id] = result;
                drawn = true;
                delete cur.inputs;
                cur.state = null;
                if (slot) slot.state = null;
                self._redraws[id] = again;
                var notice = el && el.querySelector('.aov-render-error');
                if (notice) notice.remove();
                var view = self.views[id] = result.view;
                // Before anything measures it (_fitAspect, _fitCorrection).
                self._keepDrawingSize(self._elOf(id));
                (self._signals[id] || []).forEach(function(sig) {
                    self._attachSignal(view, sig.signal, sig.callback);
                });
                self._attachClick(id, view);
                self._attachHover(id, view);
                self._attachTouch(id, view);
                self._attachReadout(id);
                self._legendZoomWatch(id, view, s, result.vgSpec);
                self._refLabelsWatch(id, view);
                self._mapZoom(id, view, result.vgSpec);
                self._frameSync(id, view);
                self._selectEmbedded(id, view);
                if (cur.watchShared) cur.watchShared(view);
                self._restoreInputFocus(focus);
                // Run anything queued before the view was ready (e.g. appendData)
                var pending = self._pending[id] || [];
                delete self._pending[id];
                pending.forEach(function(fn) { fn(view); });
                // Bounded correction passes for JS-sized specs whose
                // rendered chrome overshoots the computed budget. Pure-width
                // corrections adjust the mounted view in place via
                // _refitOnRelayout so fresh embeds draw one canvas instead
                // of running vegaEmbed twice; compiled layout remedies still
                // re-embed. Not for an embed a newer spec has superseded
                // before it resolved: its correction would describe the old
                // chrome and be read by the newer spec's first render.
                var refit = self._refitOnRelayout(id, view, function(budget) { doEmbed(budget); }, tok, gen);
                self._relayoutOnZoomClear(id, view, result.vgSpec);
                var fitted = null;
                if (self._gens[id] === gen && self._embedTok[id] === tok && !self._fitAspect(id, view, function(budget) { doEmbed(budget); })) {
                    fitted = refit ? refit() : (self._fitCorrection(id, function(budget) { doEmbed(budget); }), null);
                }
                var finish = function() {
                    settle();
                    if (self.views[id] === view && self._gens[id] === gen && self._embedTok[id] === tok) {
                        var curEl = self._elOf(id);
                        self._keepDrawingSize(curEl);
                        var reset = curEl && curEl.querySelector('.aov-zoom-reset');
                        if (reset) {
                            var o = view.origin(), pad = view.padding();
                            reset.style.left = (o[0] + pad.left + 6) + 'px';
                            reset.style.top = (o[1] + pad.top + 6) + 'px';
                        }
                        if (slot) slot.area.style.minHeight = '';
                        self._watchScrollFrame(id);
                        self._syncCsvEntries(id);
                    }
                    return result;
                };
                if (!fitted) return finish();
                return fitted.then(finish, function(err) { settle(); throw err; });
            }).catch(function(err) { settle(); throw err; });
        };

        // A host-theme change re-embeds like a resize does: the current
        // spec (picker assignment, update_spec data) and live rows carry over.
        self._reembeds[id] = doEmbed;
        // The first render waits for the parsed page (_afterParse), and the
        // resize observer starts from the width that render is sized for.
        return self._afterParse(function() {
            if (self._embedTok[id] !== tok) return;
            self._shareBoundInputs(id, cur);
            slot = self._watchViewport(id, el);
            // Registration settles the embed promise for a deferred figure.
            // Signal handlers are stored until its first view arrives.
            if (slot && !slot.near) return Promise.resolve();
            self._observeResize(id, spec);
            return doEmbed();
        });
    },

    // Runs fn once the HTML parser has finished the page. A plot embedded by
    // an inline script while the page loads would otherwise be measured
    // before the parser reaches the rest of its container: the plots after
    // it in a grid or flex row do not exist yet, so an auto-fit grid or a
    // wrapping flex row hands the first plot the whole row. An htmx swap
    // inserts its whole fragment before running its scripts, so embeds
    // after load run fn at once.
    _afterParse: function(fn) {
        if (document.readyState !== 'loading') return fn();
        return new Promise(function(resolve, reject) {
            document.addEventListener('DOMContentLoaded', function() {
                try { resolve(fn()); } catch (err) { reject(err); }
            }, {once: true});
        });
    },

    // Set up resize observer for responsive re-embed: container-sized
    // specs, and _aov-marked ones (a remap can make them container-sized).
    // A plot whose container offered no width when it embedded re-sizes
    // as soon as it does (_measurableAgain); other width changes are
    // coalesced.
    _observeResize: function(id, spec) {
        var self = this;
        if (spec._aov || self._fitSized(spec) || self._reflowRow(spec)) {
            var el = self._elOf(id);
            if (el && el.parentElement && window.ResizeObserver) {
                var timer = null;
                var lastWidth = el.parentElement.clientWidth;
                var ro = new ResizeObserver(function() {
                    var newWidth = el.parentElement ? el.parentElement.clientWidth : 0;
                    if (self._measurableAgain(id, el)) {
                        lastWidth = newWidth;
                        clearTimeout(timer);
                        // Re-embedding replaces the drawing synchronously, changing
                        // the observed container's height mid-delivery and firing a
                        // `ResizeObserver loop completed with undelivered
                        // notifications` error event. A 0 ms task runs right after
                        // the pass completes, still without the 200 ms debounce.
                        timer = setTimeout(function() { if (self._observers[id] === ro) self._resizeReembed(id); }, 0);
                        return;
                    }
                    if (newWidth === lastWidth || newWidth < 50) return;
                    lastWidth = newWidth;
                    clearTimeout(timer);
                    timer = setTimeout(function() { if (self._observers[id] === ro) self._resizeReembed(id); }, 200);
                });
                ro.observe(el.parentElement);
                // Clean up on element removal
                self._observers = self._observers || {};
                if (self._observers[id]) { self._observers[id].disconnect(); }
                self._observers[id] = ro;
            }
        }
    },

    // --- Keyboard access to a plot's scroll frame ---
    // A plot wider than its `.aov-plot-area` scrolls inside it (aov.css), and a
    // canvas holds nothing that takes the focus. So while the frame scrolls it
    // is a named tab stop itself, where the arrow keys scroll it. Without that,
    // Chrome reaches it as a stop with no name, and a browser that does not
    // make scrollers focusable does not reach it.
    // A plot that fits adds no stop. The frame outlives a re-embed, so the
    // reader's focus does too. A name needs a role, and
    // `figure` is what the frame holds. Not `group`: Pico lays `[role=group]`
    // out as an inline-flex button row. Not `region`: a landmark per plot, and
    // two untitled plots then fail axe's `landmark-unique`.
    _watchScrollFrame: function(id) {
        var self = this, el = self._els[id], area = el && el.closest('.aov-plot-area');
        if (!area) return;
        if (self._scrollFrames[id]) self._scrollFrames[id].disconnect();
        if (window.ResizeObserver) {
            // The frame for a changed container, the drawing for a view that
            // grew with its data (each embed draws a new one).
            var ro = self._scrollFrames[id] = new ResizeObserver(function() { self._syncScrollFrame(id); });
            ro.observe(area);
            var marks = el.querySelector('.marks');
            if (marks) ro.observe(marks);
        }
        self._syncScrollFrame(id);
    },
    _syncScrollFrame: function(id) {
        // A plot whose width follows data still loading from a URL fits its
        // frame until the data arrives, and dropping the tab stop then would
        // drop the reader's focus. The embed measures again when it settles.
        var self = this, el = this._els[id], area = el && el.closest('.aov-plot-area');
        if (!area || this._inFlight[id]) return;
        var slot = this._viewports[id];
        if (slot && slot.near && area.offsetHeight) slot.height = area.offsetHeight + 'px';
        this._syncFrameStop(area, function() { return self._scrollFrameName(id, area); });
        this._syncReadoutInput(id);
    },
    // A frame is a named tab stop while it scrolls, and no stop otherwise.
    _syncFrameStop: function(frame, name) {
        // Within 2 px is no scrolling to speak of: a tab stop or a faded edge
        // for so little travel would only cut the drawing's edge. (A fitted
        // figure is corrected until it fits; this is for an authored width or
        // a figure whose overflow narrowing cannot remove.) The computed
        // overflow keeps a frame on a page without aov.css, which does not
        // scroll, out of the tab order.
        var style = getComputedStyle(frame);
        var scrolls = function(overflow, over) { return (overflow === 'auto' || overflow === 'scroll') && over > 2; };
        if (scrolls(style.overflowX, frame.scrollWidth - frame.clientWidth) ||
            scrolls(style.overflowY, frame.scrollHeight - frame.clientHeight)) {
            frame.setAttribute('tabindex', '0');
            frame.setAttribute('role', 'figure');
            frame.setAttribute('aria-label', name());
        } else {
            frame.removeAttribute('tabindex');
            frame.removeAttribute('role');
            frame.removeAttribute('aria-label');
        }
        this._syncFrameEdges(frame);
    },
    // The edges a sideways-scrolling frame continues past, as its
    // `data-aov-continues` ("left", "right" or "left right"; none while it
    // fits), which aov.css fades: a touch screen or an overlay scrollbar shows
    // no scrollbar until the reader scrolls. The frame's own scroll listener
    // keeps it current; it holds the frame, never a view.
    _syncFrameEdges: function(frame) {
        var self = this;
        if (!frame._aovEdges) {
            frame._aovEdges = true;
            frame.addEventListener('scroll', function() { self._syncFrameEdges(frame); }, {passive: true});
        }
        var style = getComputedStyle(frame), over = frame.scrollWidth - frame.clientWidth, edges = [];
        if ((style.overflowX === 'auto' || style.overflowX === 'scroll') && over > 2) {
            // scrollLeft runs from 0 at the start to `over` left to right, and
            // to -`over` right to left; within 1 px is the edge itself.
            var rtl = style.direction === 'rtl', s = Math.abs(frame.scrollLeft);
            var before = s > 1, after = s < over - 1;
            if (rtl ? after : before) edges.push('left');
            if (rtl ? before : after) edges.push('right');
        }
        var value = edges.join(' ');
        if (!value) frame.removeAttribute('data-aov-continues');
        else if (frame.getAttribute('data-aov-continues') !== value) frame.setAttribute('data-aov-continues', value);
    },
    // A plot in a captioned figure is named by the figure's text alternative
    // (`data-aov-description`, written by `with_plot_caption`: its `alt`, or
    // the caption's title and short summary). It goes into the spec's
    // `description`, which Vega writes as the `aria-label` of the plot's
    // `role="graphics-document"` element, so a screen reader announces the
    // plot by it. A spec with its own `description` keeps it. Applied to the
    // embed's own copy of the spec, on every embed.
    _withDescription: function(el, s) {
        if (s.description) return s;
        var named = el && el.closest('[data-aov-description]');
        if (named) s.description = named.getAttribute('data-aov-description');
        return s;
    },
    // The title of the caption of the figure around `el` (as the HTML download
    // reads it).
    _captionTitle: function(el) {
        var figure = el.closest('figure');
        var caption = figure && figure.querySelector('figcaption .caption-header strong');
        return caption && caption.textContent.trim();
    },
    // --- The accessible names of a figure's controls ---
    // A page of several figures shows the same controls on each, so a screen
    // reader listing the page's buttons could not tell which figure a "Show
    // intervals" or "Reset zoom" acts on (snag aov-figure-chrom-1490d03d). A
    // control the runtime adds to a figure is named "<its words>: <the
    // figure's name>", its words without the symbols that decorate them, as
    // `with_plot_caption` names the controls Julia draws. LOCKSTEP:
    // `_control_words` and `_control_label` in src/caption_actions.jl.
    _CONTROL_DECORATION: /^[\s\p{S}\uFE0E\uFE0F\u200D]+|[\s\p{S}\uFE0E\uFE0F\u200D]+$/gu,
    // A control's words without spaces, symbols ("⬇", "▾") or emoji joiners
    // at either end; words of symbols alone stay as they are.
    _controlWords: function(word) {
        word = String(word);
        return word.replace(this._CONTROL_DECORATION, '') || word;
    },
    // The name of a control showing `word` in a figure named `name`, or null
    // when that is just its own text.
    _controlLabel: function(word, name) {
        var words = this._controlWords(word);
        if (name && name.trim()) return words + ': ' + name.trim();
        return words === String(word) ? null : words;
    },
    // The name of the figure around `el`: its `data-aov-name`, which
    // `with_plot_caption` writes (the caption's title, else the figure's
    // alt or short summary), else its caption's title.
    _figureName: function(el) {
        var named = el.closest('[data-aov-name]');
        return named ? named.getAttribute('data-aov-name') : this._captionTitle(el);
    },
    // Names control `b`, which is in the page and shows `word`. A control
    // whose text is not its words (the frame player's ▶) keeps `word` as its
    // name; one that would only repeat its own text has none.
    _nameControl: function(b, word) {
        var label = this._controlLabel(word, this._figureName(b));
        if (label === null && b.textContent !== String(word)) label = String(word);
        if (label === null) b.removeAttribute('aria-label'); else b.setAttribute('aria-label', label);
    },
    // "Scrollable plot", then what the reader knows the plot by: its caption's
    // title, or else the spec's own title.
    _scrollFrameName: function(id, area) {
        var word = this._texts(area)('scrollable');
        var title = this._captionTitle(area) || this._specTitle(id);
        return title ? word + ': ' + title : word;
    },
    _specTitle: function(id) {
        var title = this._cur[id] && this._cur[id].spec.title;
        if (title && title.text !== undefined) title = title.text;
        return Array.isArray(title) ? title.join(' ') : title;
    },

    // A plot's container changed width: re-embed it at the new width when it is
    // container-sized. A fixed-width plot is left alone — a re-embed would only
    // replace its view and drop its legend selection — unless it is an
    // auto-wrapped facet whose row now fits a different number of panels, or
    // a panel row that reflows differently at the new width (_rowChanged).
    // Reads the current spec, so a remap can turn a plot responsive or back.
    // Returns whether it re-embedded.
    _resizeReembed: function(id) {
        var cur = this._cur[id], again = this._reembeds[id];
        if (!cur || !again) return false;
        if (!this._fitSized(cur.spec) &&
            !(this._autoColumns(cur.spec) && this._wrapChanged(id, cur.spec)) &&
            !this._rowChanged(id, cur.spec)) return false;
        again();
        return true;
    },

    // Whether a panel row of authored widths (_reflowRow) must be drawn
    // again at its container's width: it reflows there and did not, or into
    // another count; it reflowed and need not there (a wider frame tries
    // the authored row again); or its authored row now runs past the frame.
    // Not while the container offers no width.
    _rowChanged: function(id, spec) {
        var row = this._reflowRow(spec), el = this._elOf(id);
        var budget = row && el ? this._sizingBudget(el, spec) : null;
        if (budget === null) return false;
        var info = (this._computedWidths || {})[id];
        if (!info) return true;
        var reflowed = info.kind === 'wrap';
        if (this._remedyFor(id, 'reflow', budget))
            return !reflowed || this._wrapColumns(this._reflowed(spec, row), budget, false) !== info.estimate;
        if (reflowed) return true;
        var drawing = el.querySelector('canvas.marks, svg.marks');
        return !!drawing && drawing.clientWidth > budget + 2;
    },

    // Whether an auto-wrapped facet with authored panel widths would now wrap
    // into a different number of columns than its last embed estimated. One
    // never sized (embedded while hidden) is due.
    _wrapChanged: function(id, spec) {
        var info = (this._computedWidths || {})[id];
        if (!info || info.kind !== 'wrap') return true;
        var el = this._elOf(id);
        var budget = el ? this._sizingBudget(el, spec) : null;
        return budget !== null && this._wrapColumns(spec, budget, false) !== info.estimate;
    },

    // --- Host theme ---
    // The page's light/dark choice reaches a plot through the CSS `color`
    // its element inherits. Vega's canvas cannot resolve `currentColor`
    // (it paints black), so the runtime resolves the colour itself and
    // embeds with a Vega-Lite config that draws the chrome (axes, legends,
    // facet headers, titles, unencoded text) in it on a transparent
    // background, in the element's font. A page may also restyle plots
    // through `--aov-*` custom properties (_HOST_LOOK). Only default
    // colours follow the page. Authored mark colours and palettes win.
    // The spec's own `config` wins key by key (vega-lite merges the embed
    // config under it).
    // Page default: `window.AoV.theme` (`vega_head(theme=...)`); per plot:
    // `spec._aov.theme` (`config(theme=...)`). Values: 'host' or 'none'.
    _themeOn: function(spec) {
        var t = spec && spec._aov && spec._aov.theme;
        if (t === undefined || t === null) t = window.AoV && window.AoV.theme;
        return (t === undefined || t === null ? 'host' : t) === 'host';
    },
    _rgba: function(css) {
        var m = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)(?:\s*[,\/]\s*([\d.]+)(%?))?\s*\)$/.exec(css || '');
        if (!m) return null;
        var a = m[4] === undefined ? 1 : parseFloat(m[4]) / (m[5] ? 100 : 1);
        return [+m[1], +m[2], +m[3], a];
    },
    _withAlpha: function(c, a) {
        return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (+(c[3] * a).toFixed(3)) + ')';
    },
    // WCAG relative luminance of a colour from _rgba (its alpha is ignored).
    _luminance: function(c) {
        var lin = function(v) { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
        return 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]);
    },
    // Light text (closer to white than to black by WCAG contrast): the plot
    // sits on a dark page.
    _lightText: function(c) {
        return this._luminance(c) > 0.179;
    },
    // On dark pages a lighter blue keeps the first series and uncoloured
    // marks visible. On white, deepen orange (2.55:1 to 3.30:1) and deepen
    // red with it so the two remain distinct with reduced green sensitivity.
    // Copy the scheme so an explicit tableau10 still gets Vega's colours.
    _DARK_FIRST: '#4893e2',
    _hostCategory: function(dark) {
        var cat = (typeof vega !== 'undefined' && vega.scheme && vega.scheme('tableau10')) || null;
        if (!cat) return null;
        cat = cat.slice();
        if (dark) {
            cat[0] = this._DARK_FIRST;
        } else {
            cat[1] = '#d67400';
            cat[2] = '#b2182b';
        }
        return cat;
    },
    // The theme vega-tooltip shows the tooltips of a plot in `el` with, so
    // that a tooltip reads as one surface in the page's own colours, as the
    // plot's chrome does: the background behind the plot and its text colour.
    // The surface is opaque: under clear cells, vega-tooltip's .95 lets the
    // page's text show through the tooltip's. The border reproduces its light
    // look for black text on white (#d9d9d9). Keys are the text colour at .75,
    // not the .5 that vega-tooltip's #808080 is on white: on Pico's text colours
    // .65 and below fall under WCAG AA contrast (3.95:1 on its light page).
    // All plots share one tooltip element, and vega-tooltip sets
    // `<theme>-theme` on it while a plot's tooltip shows, so every distinct
    // look is a theme of its own: one rule, written once. The rule ranks with
    // vega-tooltip's defaults and comes right after them, so a page's own
    // `#vg-tooltip-element` rules still win.
    // An opaque surface in the page's colours for chrome drawn over a plot
    // (the tooltip, a map's reset control): the page's text colour on its
    // background.
    _surfaceLook: function(el) {
        var cs = el ? getComputedStyle(el) : null;
        var text = (cs && this._rgba(cs.color)) || [0, 0, 0, 1];
        var back = (el && this._rgba(this.hostBackground(el))) || [255, 255, 255, 1];
        // Text that cannot be read on that background is not read on it: a
        // background image or gradient may differ from its solid fallback.
        // Pick a surface for the text when that fallback is unreadable.
        var lt = this._luminance(text), lb = this._luminance(back);
        if ((Math.max(lt, lb) + 0.05) / (Math.min(lt, lb) + 0.05) < 3) {
            back = this._lightText(text) ? [32, 32, 32, 1] : [255, 255, 255, 1];
        }
        return {surface: this._withAlpha(back, 1), color: this._withAlpha(text, 1),
            border: this._withAlpha(text, 0.15), key: this._withAlpha(text, 0.75)};
    },
    _tooltipTheme: function(el) {
        var l = this._surfaceLook(el);
        var surface = l.surface, color = l.color, border = l.border, key = l.key;
        var look = [surface, color, border, key].join('|');
        var theme = this._tipThemes[look];
        if (theme) return theme;
        theme = this._tipThemes[look] = 'aov' + Object.keys(this._tipThemes).length;
        var sel = '#vg-tooltip-element:where(.' + theme + '-theme)';
        this._tipStyle.appendChild(document.createTextNode(
            sel + '{background-color:' + surface + ';border-color:' + border + ';color:' + color + '}' +
            sel + ' table tr td.key{color:' + key + '}'));
        return theme;
    },
    // The Vega-Lite config for a plot element's resolved text colour, font
    // and look (_hostLook). Alphas reproduce Vega's defaults for black text
    // on white (domain and ticks #888, grid and view frame #ddd).
    // Non-colour legends beside a colour encoding (`shape`, `size`,
    // `opacity`, `strokeDash`, `strokeWidth`) take `text` through
    // `symbolBaseFillColor` (baked by Vega-Lite into filled marks' non-fill
    // legends, then stripped in `_themedOpts` so Vega keeps its transparent
    // base fill on stroke-only legends) and `symbolBaseStrokeColor`.
    // A page's `--aov-category` replaces the default range in either theme.
    hostThemeConfig: function(el) {
        var cs = el ? getComputedStyle(el) : null;
        var c = (cs && this._rgba(cs.color)) || [0, 0, 0, 1];
        var text = this._withAlpha(c, 1), soft = this._withAlpha(c, 0.467), faint = this._withAlpha(c, 0.133);
        var cfg = {
            background: 'transparent',
            title: {color: text, subtitleColor: soft},
            axis: {labelColor: text, titleColor: text, domainColor: soft, tickColor: soft, gridColor: faint},
            legend: {labelColor: text, titleColor: text, symbolBaseFillColor: text, symbolBaseStrokeColor: text},
            header: {labelColor: text, titleColor: text},
            view: {stroke: faint},
            text: {color: text},
            style: {'aov-ink': {color: text}, 'aov-ink-stroke': {stroke: text}, 'aov-ink-fill': {fill: text}}
        };
        var background = this.hostBackground(el);
        cfg.style['aov-background'] = {color: background};
        cfg.style['aov-background-stroke'] = {stroke: background};
        cfg.style['aov-background-fill'] = {fill: background};
        var dark = this._lightText(c), category = this._hostCategory(dark);
        if (category) cfg.range = {category: category};
        if (dark && category) {
            cfg.mark = {color: category[0]};
            // Rules drawn in the default mark colour (an uncoloured
            // ribbon's interval drawing, src/ribbon_view.jl) follow it.
            cfg.style['aov-mark-color'] = {color: category[0]};
        }
        if (cs) this._hostLook(cfg, el, cs);
        return cfg;
    },
    // A page's plot look: CSS custom properties set on the plot element or
    // any ancestor (`html[data-look=x] { --aov-grid-color: #eee }`), read
    // from its computed style, so `var(...)` tokens, `currentColor` and
    // `light-dark()` resolve where the plot sits. Each row: property,
    // config group, config key, and the group's settings that `none`
    // applies (the part leaves the plot).
    // `--aov-category` and `--aov-diverging` (comma-separated colour lists,
    // _HOST_RANGES) are the default categorical range and the range of a
    // diverging scale (`scales(Color=(; mid))` without a `colormap`): explicit
    // scale ranges, schemes and mark colours keep theirs.
    // LOCKSTEP: the property table in `vega_head`'s docstring
    // (src/js_runtime.jl) and test/host_look.js.
    _HOST_LOOK: [
        ['--aov-axis-label-color', 'axis', 'labelColor'],
        ['--aov-axis-title-color', 'axis', 'titleColor'],
        ['--aov-grid-color', 'axis', 'gridColor', {grid: false}],
        ['--aov-tick-color', 'axis', 'tickColor', {ticks: false}],
        ['--aov-domain-color', 'axis', 'domainColor', {domain: false}],
        ['--aov-view-color', 'view', 'stroke', {stroke: null}],
        ['--aov-legend-label-color', 'legend', 'labelColor'],
        ['--aov-legend-title-color', 'legend', 'titleColor'],
        ['--aov-header-label-color', 'header', 'labelColor'],
        ['--aov-header-title-color', 'header', 'titleColor']
    ],
    // Colour-list properties, each the Vega-Lite config range it sets, and the
    // fewest colours it takes (a diverging range interpolates from its low
    // colour through its middle one to its high one).
    _HOST_RANGES: [
        ['--aov-category', 'category', 1],
        ['--aov-diverging', 'diverging', 2]
    ],
    _hostLook: function(cfg, el, cs) {
        var probe = null;
        // A CSS value as the browser computes it on a hidden child of `el`
        // (null when it is no valid `prop`).
        var computed = function(prop, value) {
            if (!probe) {
                probe = document.createElement('span');
                probe.style.display = 'none';
                el.appendChild(probe);
            }
            probe.style[prop] = '';
            probe.style[prop] = value;
            return probe.style[prop] ? getComputedStyle(probe)[prop] : null;
        };
        var invalid = function(name, value, what) {
            console.warn('AoV: ' + name + ' is not ' + what + ': ' + value);
        };
        try {
            var font = this._hostFont(cs, computed, invalid);
            if (font) cfg.font = font;
            this._HOST_LOOK.forEach(function(p) {
                var v = cs.getPropertyValue(p[0]).trim();
                if (!v) return;
                if (p[3] && v.toLowerCase() === 'none') { Object.assign(cfg[p[1]], p[3]); return; }
                var color = computed('color', v);
                if (color) cfg[p[1]][p[2]] = color; else invalid(p[0], v, 'a CSS colour');
            });
            var self = this;
            this._HOST_RANGES.forEach(function(p) {
                var list = cs.getPropertyValue(p[0]).trim();
                if (!list) return;
                var colors = self._splitTopLevel(list).map(function(v) {
                    var color = computed('color', v);
                    if (!color) invalid(p[0], v, 'a CSS colour');
                    return color;
                });
                if (colors.length < p[2]) { invalid(p[0], list, 'a list of at least ' + p[2] + ' CSS colours'); return; }
                // A palette with a hole would shift every later category's colour.
                if (!colors.every(Boolean)) return;
                cfg.range = Object.assign({}, cfg.range);
                cfg.range[p[1]] = colors;
            });
        } finally {
            if (probe) probe.remove();
        }
    },
    // The plot font: `--aov-font`, else the element's own font-family when
    // the page set one. A page left on the browser's default font (Chrome:
    // "Times New Roman") keeps Vega's sans-serif.
    _hostFont: function(cs, computed, invalid) {
        var own = cs.getPropertyValue('--aov-font').trim();
        if (own) {
            var font = computed('fontFamily', own);
            if (!font) invalid('--aov-font', own, 'a CSS font-family');
            return font;
        }
        if (this._uaFont === undefined) this._uaFont = computed('fontFamily', 'initial');
        return cs.fontFamily && cs.fontFamily !== this._uaFont ? cs.fontFamily : null;
    },
    // A captioned figure has its own spacing below the drawing. Trim Vega's
    // bottom padding to the largest letter overhang across the plot's fonts
    // and sizes plus one clear row. Measuring by font keeps matching figures
    // aligned even when only one title has descenders. Keep the top and sides
    // at 5 px, respect explicit padding and leave Vega's defaults in place
    // when the browser cannot measure text.
    _CAPTION_PAD: 5,
    _captionedPadding: function(el, spec, opts) {
        if (!el || typeof el.closest !== 'function' || !el.closest('figure.captioned')) return;
        var cfg = spec.config, own = opts && opts.config;
        if (spec.padding !== undefined || (cfg && cfg.padding !== undefined) || (own && own.padding !== undefined)) return;
        // Vega-Lite's default text sizes, for text the spec does not size.
        var sizes = {10: true, 11: true, 12: true, 13: true}, fonts = {};
        this._textStyles(spec, sizes, fonts);
        if (own) this._textStyles(own, sizes, fonts);
        // The plot's font, as _fontsPending reads it, else Vega's.
        var font = (cfg && typeof cfg.font === 'string' && cfg.font) || (own && typeof own.font === 'string' && own.font) || 'sans-serif';
        fonts[font] = true;
        var need = 0, self = this;
        var measured = Object.keys(fonts).every(function(f) {
            return Object.keys(sizes).every(function(h) {
                var over = self._textOverhang(f, +h);
                if (over === null) return false;
                need = Math.max(need, over);
                return true;
            });
        });
        if (!measured) return;
        var pad = this._CAPTION_PAD;
        spec.padding = {top: pad, left: pad, right: pad, bottom: need + 1};
    },
    // The text sizes and fonts a spec states, anywhere but in its data and
    // AoV's records (`_aov`, `_aovSummary`): every `…fontSize` and every
    // `font`, `labelFont`, `titleFont` and `subtitleFont` (a number or a
    // string, or a Vega `{value: …}`), in its config, its marks, its guides
    // and its encodings.
    _textStyles: function(node, sizes, fonts) {
        if (!node || typeof node !== 'object') return;
        if (Array.isArray(node)) {
            for (var i = 0; i < node.length; i++) this._textStyles(node[i], sizes, fonts);
            return;
        }
        for (var k in node) {
            if (!Object.prototype.hasOwnProperty.call(node, k) || k === 'data' || k === 'datasets' ||
                    k === '_aov' || k === '_aovSummary') continue;
            var v = node[k], val = v && typeof v === 'object' && !Array.isArray(v) ? v.value : v;
            if (/fontsize$/i.test(k)) {
                if (typeof val === 'number' && val > 0 && isFinite(val)) sizes[val] = true;
            } else if (/^(font|labelFont|titleFont|subtitleFont)$/.test(k)) {
                if (typeof val === 'string' && val) fonts[val] = true;
            } else this._textStyles(v, sizes, fonts);
        }
    },
    // How many whole pixels the lowest letters of `h` px text in `font`
    // (regular or bold) reach below Vega's box for that text, 0 when the box
    // holds them; null when this browser cannot measure text. Vega's box for
    // a line of text ends h − round(0.8·h) below its baseline
    // (vega-scenegraph's text bounds). Vega translates axes by half a pixel.
    // When the canvas rounds the baseline down the page, the letters use
    // that much more room. Include it before rounding the overhang up.
    _OVERHANG_TEXT: 'gjpqy()[]{}|',
    _textOverhang: function(font, h) {
        var ctx = this._measureCtx;
        if (ctx === undefined) {
            var canvas = typeof document !== 'undefined' && document.createElement('canvas');
            ctx = this._measureCtx = (canvas && canvas.getContext && canvas.getContext('2d')) || null;
        }
        if (!ctx) return null;
        var box = h - Math.round(0.8 * h), over = 0, weights = ['', 'bold '];
        for (var i = 0; i < weights.length; i++) {
            var weight = weights[i];
            // An invalid font leaves ctx.font as it was: sans-serif.
            ctx.font = weight + h + 'px sans-serif';
            ctx.font = weight + h + 'px ' + font;
            var below = ctx.measureText(this._OVERHANG_TEXT).actualBoundingBoxDescent;
            if (typeof below !== 'number' || !isFinite(below)) return null;
            over = Math.max(over, Math.ceil(below + 0.5 - box));
        }
        return over;
    },
    // `a, rgb(1, 2, 3), b` → ['a', 'rgb(1, 2, 3)', 'b']: commas inside
    // parentheses belong to their colour.
    _splitTopLevel: function(value) {
        var out = [], depth = 0, start = 0;
        for (var i = 0; i < value.length; i++) {
            var ch = value.charAt(i);
            if (ch === '(') depth++;
            else if (ch === ')') depth--;
            else if (ch === ',' && depth === 0) { out.push(value.slice(start, i)); start = i + 1; }
        }
        out.push(value.slice(start));
        return out.map(function(s) { return s.trim(); }).filter(Boolean);
    },
    // A promise that settles once the faces `font` draws plot text with
    // (regular and bold) are loaded, or null when none is pending. Canvas
    // text drawn before a web font loads stays in the fallback font, and
    // its fallback widths size the layout, so the embed waits for it.
    _fontsPending: function(font) {
        var fonts = typeof document !== 'undefined' && document.fonts;
        if (!font || !fonts || !fonts.check) return null;
        var faces = ['10px ' + font, 'bold 10px ' + font];
        try {
            if (faces.every(function(f) { return fonts.check(f); })) return null;
        } catch (err) {
            console.warn('AoV: plot font ' + font + ' is not a CSS font-family:', err);
            return null;
        }
        return Promise.all(faces.map(function(f) { return fonts.load(f); })).catch(function(err) {
            console.warn('AoV: plot font ' + font + ' did not load; drawing with the fallback:', err);
        });
    },
    // The solid drawing surface behind `el`, compositing translucent ancestors.
    // Images/gradients have no single colour; this follows their solid fallback.
    hostBackground: function(el) {
        var rgb = [0, 0, 0], remaining = 1;
        for (var n = el; n && n.nodeType === 1; n = n.parentElement) {
            var c = this._rgba(getComputedStyle(n).backgroundColor);
            if (!c) continue;
            for (var i = 0; i < 3; i++) rgb[i] += remaining * c[3] * c[i];
            remaining *= 1 - c[3];
            if (!remaining) break;
        }
        if (remaining) {
            var canvas = this._cssRGBA('Canvas', document.documentElement) || [255, 255, 255, 1];
            for (var j = 0; j < 3; j++) rgb[j] += remaining * canvas[j];
        }
        return 'rgb(' + rgb.map(Math.round).join(',') + ')';
    },
    _cssRGBA: function(color, el) {
        var direct = this._rgba(color);
        if (direct) return direct;
        var probe = document.createElement('span');
        probe.style.display = 'none';
        probe.style.color = color;
        if (!probe.style.color) return null;
        (el || document.documentElement).appendChild(probe);
        var rgba = this._rgba(getComputedStyle(probe).color);
        probe.remove();
        return rgba;
    },
    _solidBackground: function(color, el, under) {
        var back = this._rgba(under || this.hostBackground(el));
        var c = color && this._cssRGBA(color, el);
        if (!c) return this._withAlpha(back, 1);
        return 'rgb(' + c.slice(0, 3).map(function(v, i) {
            return Math.round(c[3] * v + (1 - c[3]) * back[i]);
        }).join(',') + ')';
    },
    _plotBackground: function(spec, el, config) {
        config = config || spec.config || {};
        var color = spec.background;
        if (color === undefined) color = config.background;
        var surface = this._solidBackground(color, el);
        return config.view ? this._solidBackground(config.view.fill, el, surface) : surface;
    },
    _deepMerge: function(base, over) {
        var out = Object.assign({}, base);
        Object.keys(over || {}).forEach(function(k) {
            var b = out[k], o = over[k];
            out[k] = (b && o && typeof b === 'object' && typeof o === 'object' &&
                !Array.isArray(b) && !Array.isArray(o)) ? this._deepMerge(b, o) : o;
        }, this);
        return out;
    },
    // AoV's theme inks in `spec` (a copy being embedded) take the host
    // theme's colour unless the spec set a colour other than AoV's `#333`:
    // `aov-ink` (`color=:ink`, dot-interval rules), a style Vega-Lite
    // resolves, and `aov-ink-stroke` / `aov-ink-fill` (`stroke=:ink`,
    // `fill=:ink`), whose colour the server also wrote onto every mark that
    // carries them. Background styles likewise take the local solid surface;
    // `_aov.paintDefaults` records their server-side defaults so explicit style
    // overrides survive. LOCKSTEP: `_AOV_INK_STYLES` and
    // `_apply_background_default!` (src/to_vegalite.jl).
    // `aov-mark-color` likewise, unless the spec set a mark colour other
    // than Vega-Lite's default (`_AOV_MARK_COLOR`, src/ribbon_view.jl).
    // A palette's `:ink` entries (`scales(Color=(; palette=[:ink, …]))`)
    // follow the `aov-ink` colour: `_aov.inkPalette` records the range as
    // written and the ink entries' positions, and every colour scale with
    // exactly that range takes the host ink there, so the category's marks
    // and legend symbol do. LOCKSTEP: `_record_ink_palette!`
    // (src/to_vegalite.jl).
    _hostInk: function(spec, theme, el, config) {
        var styles = spec.config && spec.config.style;
        if (!styles) return;
        var paint = [], ink = null;
        var defaults = (spec._aov && spec._aov.paintDefaults) || {};
        Object.keys(theme.style).forEach(function(name) {
            var prop = Object.keys(theme.style[name])[0], own = styles[name];
            var background = Object.prototype.hasOwnProperty.call(defaults, name);
            var base = background ? defaults[name] : name === 'aov-mark-color' ? '#4c78a8' : '#333';
            if (!own || own[prop] !== base) return;
            own[prop] = background ? this._plotBackground(spec, el, config) : theme.style[name][prop];
            if (name === 'aov-ink') ink = own[prop];
            if (prop !== 'color') paint.push([name, prop, own[prop], base]);
        }, this);
        var pal = ink && spec._aov && spec._aov.inkPalette;
        var palKey = pal && Array.isArray(pal.range) && Array.isArray(pal.ink) ? JSON.stringify(pal.range) : null;
        if (!paint.length && !palKey) return;
        (function walk(node) {
            if (Array.isArray(node)) { node.forEach(walk); return; }
            if (!node || typeof node !== 'object') return;
            var style = node.style;
            paint.forEach(function(p) {
                var styled = style === p[0] || (Array.isArray(style) && style.indexOf(p[0]) !== -1);
                if (styled && node[p[1]] === p[3]) node[p[1]] = p[2];
            });
            var enc = palKey && node.encoding;
            if (enc && typeof enc === 'object') ['color', 'stroke', 'fill'].forEach(function(ch) {
                var sc = enc[ch] && enc[ch].scale;
                if (!sc || !Array.isArray(sc.range) || JSON.stringify(sc.range) !== palKey) return;
                sc.range = sc.range.slice();
                pal.ink.forEach(function(i) { sc.range[i] = ink; });
            });
            Object.keys(node).forEach(function(k) {
                if (k !== 'data' && k !== 'datasets' && k !== 'config') walk(node[k]);
            });
        })(spec);
    },
    // `opts` for one embed of `spec` into plot `id`, with the host theme
    // applied. Records the theme so refreshTheme can tell when it changed.
    _configInk: function(config, ink) {
        if (!config || typeof config !== 'object') return config;
        if (Array.isArray(config)) return config.map(function(v) { return this._configInk(v, ink); }, this);
        var out = {};
        Object.keys(config).forEach(function(k) {
            var value = config[k];
            out[k] = value === 'currentColor' && /(?:color|fill|stroke|background)$/i.test(k) ?
                ink : this._configInk(value, ink);
        }, this);
        return out;
    },
    // Strip the host theme's `symbolBaseFillColor` from the compiled Vega
    // config unless the spec or embed options authored it. Vega-Lite has
    // already baked it into filled marks' non-fill legends
    // (`encode.symbols.update.fill`), where Vega-Lite otherwise hardcodes
    // `"black"`, while Vega applies the config key to every legend without a
    // `fill` scale — including stroke legends (`Lines`, `Rule`,
    // `symbolType: "circle"`), which must keep Vega's `"transparent"` fill.
    _stripHostLegendBaseFill: function(vg, color) {
        if (vg && vg.config && vg.config.legend && vg.config.legend.symbolBaseFillColor === color) {
            delete vg.config.legend.symbolBaseFillColor;
        }
        return vg;
    },
    _isVegaSpec: function(spec, opts) {
        return (opts && opts.mode === 'vega') ||
            Boolean(spec && typeof spec.$schema === 'string' && /\/schema\/vega\/v/.test(spec.$schema));
    },
    // With `look`, an element an image takes its colours from instead of
    // the plot element (_lightImageURL): the plot's theme key stays, and an
    // image has no tooltip.
    _themedOpts: function(id, spec, opts, look) {
        if (!this._themeOn(spec)) { if (!look) delete this._themeKeys[id]; return opts; }
        var el = look || this._elOf(id);
        var cfg = this.hostThemeConfig(el), tip = look ? null : this._tooltipTheme(el);
        if (!look) this._themeKeys[id] = this._themeKey(cfg, tip);
        // Resolve neutral config colours for both SVG and canvas. Keep
        // authored colours and caller-owned options intact; each render
        // reads currentColor again from its host.
        var own = this._configInk(opts.config, cfg.title.color);
        if (spec.config) spec.config = this._configInk(spec.config, cfg.title.color);
        this._hostInk(spec, cfg, el, this._deepMerge(own || {}, spec.config));
        var ownBaseFill = Boolean((own && own.legend && own.legend.symbolBaseFillColor !== undefined) ||
            (spec.config && spec.config.legend && spec.config.legend.symbolBaseFillColor !== undefined));
        var baseFill = cfg.legend.symbolBaseFillColor;
        var isVega = this._isVegaSpec(spec, opts);
        if (isVega) delete cfg.legend.symbolBaseFillColor;
        var themed = Object.assign({}, opts, {config: this._deepMerge(cfg, own)});
        if (!ownBaseFill && !isVega) {
            var self = this, prevPatch = themed.patch;
            themed.patch = function(vg) {
                if (typeof prevPatch === 'function') vg = prevPatch(vg);
                return self._stripHostLegendBaseFill(vg, baseFill);
            };
        }
        if (look) themed.tooltip = false;
        else if (opts.tooltip === undefined) themed.tooltip = {theme: tip};
        return themed;
    },
    // What a themed drawing depends on: its config and its tooltip's look.
    _themeKey: function(cfg, tip) {
        return JSON.stringify(Object.assign({tooltip: tip}, cfg));
    },
    // Re-embed every themed plot whose host colours, font or look changed. Runs on
    // prefers-color-scheme changes and on class / data-theme / style
    // changes of <html> and <body>; call it after switching a theme by
    // other means (e.g. a class on a wrapper element).
    refreshTheme: function() {
        var self = this;
        Object.keys(self._themeKeys).forEach(function(id) {
            var el = self._els[id], again = self._reembeds[id];
            if (!el || !el.isConnected || !again) return;
            if (self._themeKey(self.hostThemeConfig(el), self._tooltipTheme(el)) !== self._themeKeys[id]) again();
        });
        self._refreshCellThemes();
    },
    _watchTheme: function() {
        if (this._themeWatch || typeof document === 'undefined') return;
        // Install the shared tooltip sheet even with theme=:none or without
        // aov.css. A move onto a mark under the previous tooltip must reach
        // the mark on that very move. Keep explicit host rules in control.
        // The bare embed in src/to_html.jl carries the same rule.
        this._tipStyle = document.createElement('style');
        // As a popover (_raiseTip) it keeps the place and size it has without.
        this._tipStyle.textContent = ':where(#vg-tooltip-element.vg-tooltip){pointer-events:none}' +
            ':where(#vg-tooltip-element[popover]){margin:0;right:auto;bottom:auto;overflow:visible}';
        var head = document.head, defaults = document.getElementById('vega-tooltip-style');
        head.insertBefore(this._tipStyle, defaults ? defaults.nextSibling : head.firstChild);
        this._watchTip();
        var self = this, frame = null;
        var check = function() {
            if (frame !== null) return;
            var raf = window.requestAnimationFrame || function(f) { return setTimeout(f, 16); };
            frame = raf(function() { frame = null; self.refreshTheme(); });
            // A CSS colour transition settles after the first frame.
            setTimeout(function() { self.refreshTheme(); }, 400);
        };
        this._themeWatch = check;
        if (window.matchMedia) {
            var mq = window.matchMedia('(prefers-color-scheme: dark)');
            if (mq.addEventListener) mq.addEventListener('change', check); else if (mq.addListener) mq.addListener(check);
        }
        if (typeof MutationObserver !== 'undefined') {
            var mo = new MutationObserver(check);
            [document.documentElement, document.body].forEach(function(n) {
                if (n) mo.observe(n, {attributes: true, attributeFilter: ['class', 'data-theme', 'style']});
            });
        }
    },

    // --- The tooltip over an open dialog ---
    // All plots share one tooltip element, which vega-tooltip appends to the
    // page's body. A dialog opened with `showModal()`, a popover and a
    // full-screen element are drawn in the browser's top layer, above the
    // whole page whatever its z-index, so the tooltip of a plot inside one
    // lay behind it. While any is open, the shown tooltip is a popover of its
    // own: the top layer draws what entered it last on top.
    _watchTip: function() {
        if (typeof MutationObserver === 'undefined' || !document.body || !document.body.showPopover) return;
        var self = this, tip = null;
        // vega-tooltip shows and hides the tooltip by its class.
        var shown = new MutationObserver(function() { self._raiseTip(tip); });
        var find = function() {
            var now = document.getElementById('vg-tooltip-element');
            if (!now || now === tip) return;
            shown.disconnect();
            tip = now;
            shown.observe(tip, {attributes: true, attributeFilter: ['class']});
            self._raiseTip(tip);
        };
        new MutationObserver(find).observe(document.body, {childList: true});
        find();
        // A dialog closed from the keyboard takes the tooltip of its plot along.
        document.addEventListener('close', function(event) {
            if (!tip || !tip._aovOver || tip._aovOver.indexOf(event.target) === -1) return;
            Array.from(tip.classList).forEach(function(c) { if (c === 'visible' || /-theme$/.test(c)) tip.classList.remove(c); });
        }, true);
    },
    // `_aovOver` holds the elements the tooltip was raised over; one opened
    // since then lies above it, so it is raised again. A hidden tooltip is no
    // popover: a closed one has no size, by which vega-tooltip places it. One
    // the page made a popover is the page's.
    _raiseTip: function(tip) {
        var was = tip._aovOver;
        if (!was && tip.hasAttribute('popover')) return;
        var over = !tip.isConnected || !tip.classList.contains('visible') ? [] :
            Array.from(document.querySelectorAll(':modal, :popover-open, :fullscreen')).filter(function(e) { return e !== tip; });
        if (was && over.length && over.every(function(e) { return was.indexOf(e) !== -1; })) return;
        if (was) tip.removeAttribute('popover');
        tip._aovOver = over.length ? over : null;
        if (!over.length) return;
        tip.setAttribute('popover', 'manual');
        tip.showPopover();
    },

    // Vega-Lite compiles inside vegaEmbed with no per-embed logger, so its
    // warnings carry no plot id. One permanent wrapper tags them while
    // exactly one embed is in flight (with several in flight the source is
    // ambiguous). Per-embed save/restore of console.warn interleaves across
    // concurrent embeds and leaves a growing chain of wrappers installed,
    // each keeping its plot reachable after dispose().
    _inFlight: {},
    _tagConsole: function() {
        if (this._console) return;
        var self = this, orig = this._console = {warn: console.warn, error: console.error};
        ['warn', 'error'].forEach(function(level) {
            console[level] = function() {
                var a = Array.prototype.slice.call(arguments), ids = Object.keys(self._inFlight);
                if (ids.length === 1 && !self._viewLogging) a[0] = '[' + ids[0] + '] ' + a[0];
                return orig[level].apply(console, a);
            };
        });
    },

    // A view's own dataflow messages (Vega's transforms, data loading) are
    // logged after its embed settled, often while another plot's embed is
    // in flight, so _tagConsole would tag them with that plot's id. Each
    // view therefore logs through a logger of its own (vega-embed's
    // `viewClass`), which tags them with its plot's id and leaves out
    // _emptyExtent's message. It reaches the view only through this logger,
    // which the view holds, and keeps no per-plot state.
    _viewLogging: false,
    _withViewLog: function(id, opts) {
        var self = this, patch = opts.patch, Base = opts.viewClass || vega.View, refs = null;
        var extent = null;
        var View = function(spec, viewOpts) {
            var view = null;
            var logger = vega.logger(vega.Warn, undefined, function(method, level, args) {
                args = Array.prototype.slice.call(args);
                if (method === 'warn' && self._emptyExtent(id, view, refs, args, extent)) return;
                self._viewLogging = true;
                try { console[method].apply(console, ['[' + id + '] ' + level].concat(args)); }
                finally { self._viewLogging = false; }
            });
            view = Reflect.construct(Base, [spec, Object.assign({}, viewOpts, {logger: logger})], View);
            return view;
        };
        // Extent warns synchronously, naming only the field. Keep the actual
        // operator for that call: even the same layer and field in two facet
        // cells have different inputs. Vega adds the cells as they appear,
        // including on later updates. Wrap only this view's own instances.
        View.prototype = Object.create(Base.prototype);
        var add = function() {
            var op = Base.prototype.add.apply(this, arguments);
            if (op instanceof vega.transforms.extent) {
                var transform = op.transform;
                op.transform = function(params, pulse) {
                    var previous = extent;
                    extent = this;
                    try { return transform.call(this, params, pulse); }
                    finally { extent = previous; }
                };
            }
            return op;
        };
        return Object.assign({}, opts, {viewClass: View, patch: function(vg) {
            if (typeof patch === 'function') vg = patch(vg);
            refs = self._extentRefs(vg, function() { View.prototype.add = add; });
            return vg;
        }});
    },

    // Vega 6.4 materializes the rows after a Filter in a Collect. Read the
    // one immediately after the layer partition, before Vega-Lite's validity
    // filter can turn all-missing positions into an empty mark dataset.
    // Walk only the emitting operator's input chain, never other cells or
    // their rows. An unrecognized chain gives no evidence of emptiness.
    _emptyLayerSource: function(extent) {
        var t = vega.transforms, input = extent && extent.source;
        if (!input || !Array.isArray(input.value) || input.value.length) return false;
        for (var op = input; op; op = op.source) {
            if (!(op instanceof t.collect && op.source instanceof t.filter)) continue;
            var params = op.source._argval, fields = params && params.expr && params.expr.fields;
            if (fields && fields.length === 1 && fields[0] === '__src') {
                return Array.isArray(op.value) && op.value.length === 0;
            }
        }
        return false;
    },

    // Vega takes one extent per dataset and field of a continuous scale's
    // domain and skips an extent with no finite value, so a layer with no
    // rows (a bound reference that is off, a typed-empty start) leaves the
    // domain to the other layers. It still warns `Infinite extent for
    // field "f": [Infinity, -Infinity]` for it, on every update. The
    // message is left out for an empty layer in this cell, or when every dataset
    // over that field with no finite value comes from source rows that
    // are empty. On a plot that follows a click selection, source rows the
    // selection lets none of through count as empty too: a chart opened at
    // a key whose rows are still on their way (its page carries the
    // `initial` key's), or with nothing selected, draws no rows, which is
    // what the selection asks for (snag `select-by-url-ad-bce2d734`). Rows
    // behind the Show intervals filter count as empty while it is off.
    // Literal domain arrays are tracked too: Vega ingests them as anonymous
    // datasets with field "data" (including the empty union used to keep
    // a same-colour stroke's legend separate). Rows that are there but
    // have no finite value (all missing or non-finite)
    // still warn: those are rows the layer cannot draw.
    _EMPTY_EXTENT: /^Infinite extent for field "(.*)": \[Infinity, -Infinity\]$/,
    _emptyExtent: function(id, view, refs, args, extent) {
        var m = view && refs && args.length === 1 && typeof args[0] === 'string' &&
            this._EMPTY_EXTENT.exec(args[0]);
        var list = m && Object.prototype.hasOwnProperty.call(refs, m[1]) && refs[m[1]];
        if (!list) return false;
        try {
            if (this._emptyLayerSource(extent)) return true;
            var kept = this._selectKeptBy(id, view), intervalSignal = this._INTERVALS, empty = false;
            var finiteValue = function(v) { return v != null && v !== '' && Number.isFinite(+v); };
            var none = function(root) {
                if (root.intervals && view.signal(intervalSignal) === false) return true;
                var rows = view.data(root.data);
                return !rows.length || (kept !== null && !rows.some(kept));
            };
            for (var i = 0; i < list.length; i++) {
                if (list[i].values) {
                    if (list[i].values.some(finiteValue)) continue;
                    if (list[i].values.length) return false;
                    empty = true;
                    continue;
                }
                if (list[i].roots.every(none)) { empty = true; continue; }
                // Scoped datasets cannot be read with the top-level view.data.
                if (list[i].scoped) return false;
                var get = vega.field(list[i].field);
                var finite = view.data(list[i].data).some(function(t) {
                    return finiteValue(get(t));
                });
                if (!finite) return false;
            }
            return empty;
        } catch (err) { return false; }
    },
    // The per-layer filter emitted by layers_to_vl (src/layer_to_vl.jl).
    _LAYER_FILTER: /^datum\.__src === '([^']*)'$/,
    // Field -> its domain references in a compiled Vega spec, each
    // {data, field, roots}, or {field: 'data', values} for a literal domain.
    // Each root records its dataset and whether the path to the extent is
    // gated by the interval switch. False when one of them cannot be
    // traced (then nothing is left out).
    _extentRefs: function(vg, onPartition) {
        var refs = [], byField = Object.create(null), seenRefs = new Map();
        var intervalSignal = this._INTERVALS, layerFilter = this._LAYER_FILTER;
        var domainRefs = function(d, union) {
            // A standalone array is already a domain, with no Extent.
            // An array inside a union is ingested as an anonymous dataset.
            if (Array.isArray(d)) return union ? [[null, 'data', d]] : [];
            if (!d || typeof d !== 'object' || d.signal) return [];
            if (typeof d.data === 'string' && typeof d.field === 'string') return [[d.data, d.field]];
            if (typeof d.data === 'string' && Array.isArray(d.fields)) return d.fields
                .filter(function(f) { return typeof f === 'string'; })
                .map(function(f) { return [d.data, f]; });
            if (Array.isArray(d.fields)) return d.fields.reduce(function(out, f) {
                return out.concat(domainRefs(f, true));
            }, []);
            return [];
        };
        (function walk(g, parent) {
            // Vega dataset names are local to a group. A facet can reuse a
            // top-level name for a different transform chain.
            var sources = Object.create(parent);
            (g.data || []).forEach(function(d) {
                var intervals = false;
                (d.transform || []).forEach(function(t) {
                    if (t.type !== 'filter') return;
                    if (t.expr === intervalSignal) intervals = true;
                    if (onPartition && layerFilter.test(t.expr)) onPartition();
                });
                sources[d.name] = {data: d.name, scope: sources, scoped: parent !== null,
                    source: d.source === undefined ? null : [].concat(d.source), intervals: intervals};
            });
            var facet = g.from && g.from.facet;
            if (facet && facet.name) sources[facet.name] = {data: facet.name, scope: parent,
                scoped: true, source: [].concat(facet.data), intervals: false};
            (g.scales || []).forEach(function(s) {
                var scale = vega.scale(s.type || 'linear'), meta = scale && scale.metadata;
                // Discrete and quantile domains collect values, not extents.
                if (meta && (meta.discrete || meta.quantile)) return;
                domainRefs(s.domain, false).forEach(function(ref) { refs.push({ref: ref, scope: sources}); });
            });
            (g.marks || []).forEach(function(m) { walk(m, sources); });
        })(vg || {}, null);
        var trace = function(node, seen, gated) {
            if (!node || seen.indexOf(node) >= 0) return null;
            gated = gated || node.intervals;
            if (node.source === null) return node.scoped ? null : [{data: node.data, intervals: gated}];
            var out = [];
            for (var i = 0; i < node.source.length; i++) {
                var r = trace(node.scope && node.scope[node.source[i]], seen.concat([node]), gated);
                if (!r) return null;
                out = out.concat(r);
            }
            return out;
        };
        refs.forEach(function(entry) {
            var ref = entry.ref, data = ref[0], field = ref[1], node = entry.scope[data];
            var roots = data === null ? [] : trace(node, [], false);
            if (byField[field] === false) return;
            if (!roots) { byField[field] = false; return; }
            var list = byField[field] = byField[field] || [];
            if (data === null) { list.push({field: field, values: ref[2]}); return; }
            var fields = seenRefs.get(node);
            if (!fields) seenRefs.set(node, fields = new Set());
            if (!fields.has(field)) {
                fields.add(field);
                list.push({data: data, field: field, roots: roots, scoped: node.scoped});
            }
        });
        return byField;
    },

    // Finalize a plot's current view through vega-embed's own finalize:
    // View.finalize() alone leaves the actions menu's document click
    // listener, which keeps the whole replaced view reachable.
    _finalizeView: function(id) {
        var r = this._results[id], v = this.views[id];
        if (r) r.finalize(); else if (v) v.finalize();
        delete this._results[id];
        delete this.views[id];
    },

    // Both leaving the viewport and permanent disposal stop the drawing.
    // Keep the definition and the reader's choices until permanent disposal.
    _stopDrawing: function(id) {
        if (this._renderJobs[id]) this._renderJobs[id].next = null;
        this._touchReset(id);
        this._hoverEnd(id, null);
        this._frameStop(id);
        this._finalizeView(id);
        if (this._observers && this._observers[id]) {
            this._observers[id].disconnect();
            delete this._observers[id];
        }
        if (this._scrollFrames[id]) {
            this._scrollFrames[id].disconnect();
            delete this._scrollFrames[id];
        }
        if (this._refPending[id]) clearTimeout(this._refPending[id]);
        delete this._refPending[id];
        delete this._readouts[id];
        delete this._mapPinches[id];
        delete this._legendZooms[id];
    },

    // Tear a plot down: finalize its view (removing the window/document
    // listeners that otherwise keep its data, scenegraph and canvas alive)
    // and drop every piece of per-plot state. A plot whose element stays in
    // the page keeps its last frame as a static copy (_releaseDrawing); an
    // embed still in flight is finalized, and its drawing released, when it
    // resolves.
    dispose: function(id) {
        var self = this, el = self._els[id], waiting = self._adopting[id], queued = self._pending[id];
        if (self._cur[id] && self._cur[id].unshare) self._cur[id].unshare();
        if (self._viewports[id]) self._viewportObserver.unobserve(self._viewports[id].area);
        self._stopDrawing(id);
        self._perPlotState.forEach(function(k) { if (self[k]) delete self[k][id]; });
        self._releaseDrawing(id, el);
        // A figure that was waiting to take this drawing over (an app that
        // disposes what a swap removes) draws its own; what was queued for
        // it runs on that view.
        if (waiting) {
            if (queued) self._pending[id] = queued;
            waiting.resolve(self._embed(id, self._takeRibbonViews(id, waiting.spec, false), waiting.opts,
                false, waiting.el));
        }
    },

    // A finalized view stays reachable from the drawing it leaves in the page:
    // Vega 5.33.1's View.finalize removes none of the listeners its canvas
    // handler put on the canvas (canvas → listener → handler → view), nor
    // the svg handler's listeners and the scenegraph item every svg node
    // carries as `__data__`; vega-embed's finalize leaves the actions menu,
    // whose export links close over the view. So a plot disposed while its
    // element stays in the page swaps its drawing for a static copy: a canvas
    // with the same attributes and pixels, an svg clone (cloneNode copies
    // neither listeners nor `__data__`), and no actions menu. A detached
    // element is collectable as it is and is left alone. Only vega-embed's
    // public DOM (`.marks`, `.vega-actions`) is read, no private Vega field.
    _releaseDrawing: function(id, el) {
        if (!el || !el.isConnected) return;
        var self = this;
        self._dropReadoutInput(el);
        el.querySelectorAll('canvas.marks').forEach(function(canvas) {
            try {
                var copy = document.createElement('canvas');
                Array.prototype.forEach.call(canvas.attributes, function(a) { copy.setAttribute(a.name, a.value); });
                if (canvas.width && canvas.height) {
                    var ctx = copy.getContext('2d');
                    if (!ctx) throw new Error('no 2d context for a ' + canvas.width + 'x' + canvas.height + ' canvas');
                    ctx.drawImage(canvas, 0, 0);
                }
                canvas.replaceWith(copy);
                // The replaced canvas's bitmap goes now, not when it is
                // collected. Without this, headless Chrome kept a detached
                // canvas, and so its view, reachable for a while in about 1
                // run in 10 (test/view_retention.js).
                canvas.width = canvas.height = 0;
            } catch (err) {
                // The last frame stays painted, and the canvas keeps its view.
                (self._console || console).error.call(console, '[' + id + '] AoV.dispose could not copy the drawing; ' +
                    'the plot keeps its Vega view while the drawing stays in the page:', err);
            }
        });
        el.querySelectorAll('svg.marks').forEach(function(svg) { svg.replaceWith(svg.cloneNode(true)); });
        el.querySelectorAll('.aov-zoom-reset').forEach(function(b) { b.remove(); });
        el.querySelectorAll('.vega-actions').forEach(function(menu) {
            var details = menu.closest('details');
            (details && el.contains(details) ? details : menu).remove();
        });
    },

    // Dispose every plot whose element is `root` or inside it. Walks the
    // registry rather than the DOM, so it also works on a detached subtree.
    disposeWithin: function(root) {
        var self = this;
        if (!root) return;
        Object.keys(self._els).forEach(function(id) {
            var el = self._els[id];
            if (el && (el === root || root.contains(el))) self.dispose(id);
        });
    },

    whenReady: function(id, fn) {
        // While a swapped-in figure waits to take the plot over, the view
        // that will show its rows is not settled yet (_adoptAfterSwap).
        var view = this.views[id];
        if (view && !this._adopting[id]) { fn(view); return; }
        this._pending[id] = this._pending[id] || [];
        this._pending[id].push(fn);
    },

    // --- smooth(), and linear() with a band (`_computed_fit_to_vl`, src/analysis_to_vl.jl) ---
    // Line and band are drawn from rows computed in Julia. Each
    // carries the browser's own fit as `_aovFit`: the `transform`, which
    // writes the columns the line draws, and its source `data` (absent when
    // that is the figure's top-level table). Draw that fit in `node`, a spec or a view of
    // one, for every layer `stale` holds of, and drop the layer's band, which
    // the browser cannot compute. Returns whether it changed `node`.
    _browserFits: function(node, stale) {
        var self = this, changed = false;
        if (!node || typeof node !== 'object') return false;
        ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(k) {
            if (!Array.isArray(node[k])) return;
            var params = [];
            node[k] = node[k].filter(function(l) {
                var fit = l && l._aovFit;
                if (!fit) { changed = self._browserFits(l, stale) || changed; return true; }
                if (!stale(l)) return true;
                changed = true;
                // A band stands right before its line, which takes its
                // legend selection.
                if (fit.band) { params = l.params || []; return false; }
                if (params.length) l.params = params.concat(l.params || []);
                params = [];
                delete l._aovFit;
                if (fit.data) l.data = fit.data; else delete l.data;
                // The layer's other transforms read the drawn columns, except
                // the filter that finds the computed rows in a merged table.
                l.transform = fit.transform.concat((l.transform || []).filter(function(t) {
                    return !self._LAYER_FILTER.test(t.filter || '');
                }));
                return true;
            });
        });
        changed = self._browserFits(node.spec, stale) || changed;
        // Without its last interval, a figure has no switch for them.
        if (changed && self._intervalsOffered(node) &&
            !self._units(node).some(function(l) { return l._aovInterval; })) delete node._aov.intervals;
        return changed;
    },
    // The units (layers with a mark) of a spec or a view of one.
    _units: function(node) {
        var self = this;
        if (!node || typeof node !== 'object') return [];
        return [].concat.apply(node.mark ? [node] : [],
            [].concat(node.layer || [], node.hconcat || [], node.vconcat || [], node.concat || [], node.spec || [])
                .map(function(kid) { return self._units(kid); }));
    },
    // The units that draw a fit's line from Julia's rows.
    _fitLines: function(spec) {
        return this._units(spec).filter(function(l) { return l._aovFit && !l._aovFit.band; });
    },
    // Vega-Lite drops a table no mark reads. The source rows of such a line
    // stay in the compiled `vg`, before the line's own: they are the figure's
    // data in its CSV and data tables (`_drawnDatasets`).
    _keepFitSources: function(vg, spec) {
        var self = this;
        this._fitLines(spec).forEach(function(l) {
            var source = l._aovFit.data || spec.data, name = l._aovFit.data ? source.name : self._topDataset(spec);
            var data = vg.data || [], at = data.findIndex(function(d) { return l.data && d.name === l.data.name; });
            if (!source || at === -1 || data.some(function(d) { return d.name === name; })) return;
            data.splice(at, 0, Object.assign({}, source, {name: name}));
        });
        return vg;
    },
    // A fit drawn from rows Julia computed does not follow new rows of
    // dataset `name`, its source: embed plot `id` with the browser's fit of
    // them, under the zoom and the selections the reader set. Returns whether
    // it did.
    _refitRows: function(id, name) {
        var cur = this._cur[id];
        if (!cur) return false;
        var top = this._topDataset(cur.spec);
        var over = function(l) {
            var d = l._aovFit.data;
            return d ? d.name === name : name === top;
        };
        var spec = this._cloneSpec(cur.spec, false);
        if (!this._browserFits(spec, over)) return false;
        // A re-facet's re-embed keeps the true original (remapEncoding).
        var orig = this._mappings[id] && this._cloneSpec(this._origSpecs[id], false);
        this._embed(id, spec, this._embedOpts[id], true, null, this._viewportState(this._results[id]));
        if (orig) { this._browserFits(orig, over); this._origSpecs[id] = orig; }
        return true;
    },

    updateData: function(id, data, given) {
        data = this._rowsFromColumns(data);
        var self = this;
        this.whenReady(id, function(view) {
            var name = self._datasetName(id, given);
            if (self._refuseFramed('updateData', id) ||
                    self._refuseRawRows('updateData', id, view, name, data)) return;
            self._applyRows(id, view, name, data, null);
        });
    },

    appendData: function(id, data, given, maxRows) {
        data = this._freshRows(this._rowsFromColumns(data));
        var self = this;
        this.whenReady(id, function(view) {
            var name = self._datasetName(id, given);
            if (self._refuseFramed('appendData', id) ||
                    self._refuseRawRows('appendData', id, view, name, data)) return;
            var rows = self._currentRows(id, name).concat(data);
            var trimmed = maxRows && rows.length > maxRows;
            if (trimmed) rows = rows.slice(rows.length - maxRows);
            self._applyRows(id, view, name, rows, trimmed ? null : vega.changeset().insert(data));
        });
    },

    // Rows sent column by column (`_wire_columns` in to_node.jl):
    // {n, columns: {name: column}}, where a column is an array of values, a
    // scalar shared by every row, {runs, lengths}, or a numeric sequence
    // {start, step, scale?, den?, period?} whose row i holds
    // ((start + j*step)*scale)/den with j = i % period. Rows whose keys
    // differ (a faceted figure's merged tables) come as {n, parts: [...]},
    // consecutive parts of that form (`_wire_rows`). Returns the row
    // objects the row-wise JSON would have parsed to; a row array passes
    // through unchanged. The server picks a sequence only when exactly
    // these double operations reproduce every value.
    _isColumns: function(data) {
        return !!data && typeof data === 'object' && !Array.isArray(data) &&
            typeof data.n === 'number' &&
            (Array.isArray(data.parts) || (!!data.columns && typeof data.columns === 'object'));
    },
    _rowsFromColumns: function(data) {
        if (!this._isColumns(data)) return data;
        if (Array.isArray(data.parts)) {
            var all = new Array(data.n), at = 0, that = this;
            data.parts.forEach(function(part) {
                var rows = that._rowsFromColumns(part);
                for (var r = 0; r < rows.length; r++) all[at++] = rows[r];
            });
            if (at !== data.n)
                throw new Error('AoV: a dataset of ' + data.n + ' rows arrived in parts holding ' + at);
            return all;
        }
        var n = data.n, names = Object.keys(data.columns), self = this;
        var cols = names.map(function(k) { return self._columnValues(k, data.columns[k], n); });
        var rows = new Array(n);
        for (var i = 0; i < n; i++) {
            var row = {};
            for (var j = 0; j < names.length; j++) row[names[j]] = cols[j][i];
            rows[i] = row;
        }
        return rows;
    },
    _columnValues: function(name, c, n) {
        if (Array.isArray(c)) return c;
        var out = new Array(n), i;
        if (c === null || typeof c !== 'object') {
            for (i = 0; i < n; i++) out[i] = c;
        } else if (Array.isArray(c.runs)) {
            var k = 0;
            c.runs.forEach(function(v, r) { for (var m = 0; m < c.lengths[r]; m++) out[k++] = v; });
        } else if (typeof c.start === 'number' && typeof c.step === 'number') {
            var p = c.period || n;
            for (i = 0; i < n; i++) {
                var v = c.start + (i % p) * c.step;
                if (c.scale !== undefined) v *= c.scale;
                if (c.den !== undefined) v /= c.den;
                out[i] = v;
            }
        } else {
            throw new Error('AoV: column "' + name + '" has an unknown encoding with keys ' +
                Object.keys(c).join(', '));
        }
        return out;
    },
    // A spec's inline datasets (`data.values`, `datasets` entries) sent
    // column by column, expanded in place to rows.
    _expandSpecData: function(spec) {
        var self = this;
        (function walk(v) {
            if (Array.isArray(v)) { v.forEach(walk); return; }
            if (!v || typeof v !== 'object') return;
            Object.keys(v).forEach(function(k) {
                var x = v[k];
                if (k === 'data' && x && typeof x === 'object' && !Array.isArray(x)) {
                    if (self._isColumns(x.values)) x.values = self._rowsFromColumns(x.values);
                    else if (!Array.isArray(x.values)) walk(x);
                } else if (k === 'datasets' && x && typeof x === 'object') {
                    Object.keys(x).forEach(function(name) {
                        if (self._isColumns(x[name])) x[name] = self._rowsFromColumns(x[name]);
                    });
                } else {
                    walk(x);
                }
            });
        })(spec);
        return spec;
    },
    // Shallow copies of row objects (own enumerable string keys only, so
    // Vega's enumerable `Symbol(vega_id)` is never copied onto fresh rows),
    // for cases where Vega writes onto the tuples it ingests (a second
    // concurrent view for image export, a raw Vega dataset carrying
    // transforms, a format with `parse`, or rows already ingested by a view).
    _copyRows: function(rows) {
        var n = rows.length, out = new Array(n);
        for (var i = 0; i < n; i++) {
            var r = rows[i];
            if (r && typeof r === 'object' && !Array.isArray(r)) {
                var c = {};
                for (var k in r) {
                    if (Object.prototype.hasOwnProperty.call(r, k)) c[k] = r[k];
                }
                out[i] = c;
            } else {
                out[i] = r;
            }
        }
        return out;
    },
    // Return `rows` directly when none carry Vega's enumerable `Symbol(vega_id)`
    // (the fresh-row hot path); otherwise return string-key-only shallow copies
    // so re-ingesting rows derived via `Object.assign({}, r)` / `{...r}` or from
    // a previous view never collides with a view's TupleStore on `insert`.
    _freshRows: function(rows) {
        if (!Array.isArray(rows) || !rows.length || typeof vega === 'undefined' || !vega.tupleid) return rows;
        for (var i = 0; i < rows.length; i++) {
            var r = rows[i];
            if (r && typeof r === 'object' && !Array.isArray(r) && vega.tupleid(r) !== undefined) {
                return this._copyRows(rows);
            }
        }
        return rows;
    },
    // Deep-clone a spec's small structural shell while keeping inline row
    // arrays (`data.values`, `datasets[name]`) by reference — and expanding
    // columnar wire `{n, columns}` / `{n, parts}` directly when `expand` is
    // true — instead of round-tripping expanded rows through
    // `JSON.parse(JSON.stringify(...))`. Shell properties preserve JSON
    // cloning semantics (`undefined` object keys dropped, non-finite numbers
    // as `null`, `Date` as ISO string).
    _cloneSpec: function(spec, expand) {
        var self = this;
        function cloneDatasetObj(d) {
            if (!d || typeof d !== 'object' || Array.isArray(d)) return clone(d);
            var out = {}, keys = Object.keys(d);
            for (var i = 0; i < keys.length; i++) {
                var k = keys[i], v = d[k];
                if (v === undefined) continue;
                if (k === 'values') {
                    if (expand && self._isColumns(v)) out.values = self._rowsFromColumns(v);
                    else if (Array.isArray(v)) out.values = expand ? v.slice() : v;
                    else out.values = clone(v);
                } else {
                    out[k] = clone(v);
                }
            }
            return out;
        }
        function clone(v) {
            if (v === null || typeof v !== 'object') {
                return typeof v === 'number' && !isFinite(v) ? null : v;
            }
            if (v instanceof Date) return v.toISOString();
            if (Array.isArray(v)) {
                var arr = new Array(v.length);
                for (var i = 0; i < v.length; i++) {
                    var item = v[i];
                    arr[i] = item === undefined ? null : clone(item);
                }
                return arr;
            }
            var out = {}, keys = Object.keys(v);
            for (var i = 0; i < keys.length; i++) {
                var k = keys[i], x = v[k];
                if (x === undefined) continue;
                if (k === 'data' && x && typeof x === 'object') {
                    if (Array.isArray(x)) {
                        var ds = new Array(x.length);
                        for (var j = 0; j < x.length; j++) ds[j] = cloneDatasetObj(x[j]);
                        out.data = ds;
                    } else {
                        out.data = cloneDatasetObj(x);
                    }
                } else if (k === 'datasets' && x && typeof x === 'object' && !Array.isArray(x)) {
                    var sets = {}, names = Object.keys(x);
                    for (var j = 0; j < names.length; j++) {
                        var name = names[j], entry = x[name];
                        if (entry === undefined) continue;
                        if (expand && self._isColumns(entry)) sets[name] = self._rowsFromColumns(entry);
                        else if (Array.isArray(entry)) sets[name] = expand ? entry.slice() : entry;
                        else sets[name] = clone(entry);
                    }
                    out.datasets = sets;
                } else {
                    out[k] = clone(x);
                }
            }
            return out;
        }
        return clone(spec);
    },

    // Replace the rows of the groups `data` carries (`replace_data`): every
    // row whose `key` field values equal those of a row of `data` is
    // removed and `data` inserted, in one changeset; the rows of every
    // other group stay in the view untouched.
    _keyToken: function(row, fields) {
        return JSON.stringify(fields.map(function(f) { return row[f]; }));
    },
    _hasKeyFields: function(row, fields) {
        return fields.every(function(f) { return Object.prototype.hasOwnProperty.call(row, f); });
    },
    replaceData: function(id, data, key, given) {
        data = this._freshRows(this._rowsFromColumns(data));
        var self = this, fields = [].concat(key);
        this.whenReady(id, function(view) {
            var name = self._datasetName(id, given);
            if (self._refuseFramed('replaceData', id) ||
                    self._refuseRawRows('replaceData', id, view, name, data)) return;
            var keys = new Set(data.map(function(r) { return self._keyToken(r, fields); }));
            var replaced = function(r) {
                return self._hasKeyFields(r, fields) && keys.has(self._keyToken(r, fields));
            };
            var rows = self._currentRows(id, name).filter(function(r) { return !replaced(r); });
            self._applyRows(id, view, name, rows.concat(data),
                vega.changeset().remove(replaced).insert(data));
        });
    },

    // Remove one explicitly named group without shipping replacement rows.
    // A missing key field is an error instead of a silent no-op (which would
    // be easy to mistake for a successful removal from a lowered dataset).
    removeData: function(id, values, key, given) {
        var self = this, fields = [].concat(key), token = JSON.stringify(values);
        this.whenReady(id, function(view) {
            var name = self._datasetName(id, given);
            if (self._refuseFramed('removeData', id)) return;
            var current = self._currentRows(id, name);
            if (current.length && !current.some(function(r) { return self._hasKeyFields(r, fields); })) {
                console.error('AoV.removeData: dataset "' + name + '" of plot "' + id +
                    '" lacks key field(s) ' + fields.join(', ') + '. Data left unchanged.');
                return;
            }
            var removed = function(r) {
                return self._hasKeyFields(r, fields) && self._keyToken(r, fields) === token;
            };
            if (!current.some(removed)) return;
            self._applyRows(id, view, name, current.filter(function(r) { return !removed(r); }),
                vega.changeset().remove(removed));
        });
    },

    // The name of a spec's top-level dataset: the name a page gave its table
    // (`data(table; name)`), else Vega-Lite's own `source_0`.
    _topDataset: function(spec) {
        var d = spec && spec.data;
        return (d && typeof d.name === 'string' && d.name) || 'source_0';
    },
    // The dataset a data operation addresses. No name, or `source_0`, is
    // the figure's top-level table under whatever name it carries: one a
    // page gave it, or one AoV gave an unnamed table whose rows equal a
    // named table's, so that Vega-Lite keeps the two apart (`_name_tables!`
    // in src/named_tables.jl). Vega-Lite's `source_0` is then another table.
    _datasetName: function(id, name) {
        if (name && name !== 'source_0') return name;
        return this._topDataset((this._cur[id] || {}).spec);
    },

    // A dataset's rows as the plot shows them: those a data operation set,
    // else the embedded spec's own.
    _currentRows: function(id, name) {
        return (this._liveRows[id] || {})[name] || (this._specRows[id] || {})[name] || [];
    },

    // Record `rows` as the dataset's rows — re-embeds compile with them —
    // and apply `changeset`, the same change, to the live view. A coloured
    // ribbon whose rows bring a new colour group re-embeds instead, with
    // that group's layers (_regroupRibbons), and so does a computed fit over
    // the dataset (_refitRows).
    // `rows` are the dataset's rows after `changeset`; a null changeset
    // replaces the dataset's rows with `rows` (`_replacement`).
    _applyRows: function(id, view, name, rows, changeset) {
        if (!changeset) rows = this._freshRows(rows);
        var live = this._liveRows[id] = this._liveRows[id] || {};
        live[name] = rows;
        var refit = this._refitRows(id, name);
        if (!this._regroupRibbons(id, name) && !refit) {
            var cur = this._cur[id];
            this._runRelayout(view.change(name,
                changeset || this._replacement(view, name, rows, cur && cur.spec)));
            this._maybeRestoreLegends(id);
            this._refitLabelAngles(id, view);
        }
        this._dataChanged(id);
    },

    // The changeset that replaces dataset `name`'s rows with `rows`. Vega
    // keeps the place of a category that is in the dataset before and after
    // one pulse, so a scale drawn in the rows' order (`"sort": null`, which
    // `presorted` lowers to) would keep the old order of categories that
    // new rows only reorder. A plot of `spec` with such a scale first empties
    // the dataset in a pulse of its own: the categories then take the order
    // the rows bring them in. Both pulses run before the browser paints.
    _replacement: function(view, name, rows, spec) {
        var all = function() { return true; };
        if (this._keepsRowOrder(spec)) view.change(name, vega.changeset().remove(all)).run();
        return vega.changeset().remove(all).insert(rows);
    },
    // Whether a Vega-Lite spec draws a scale in its rows' order: an
    // encoding or facet field with `"sort": null`. Rows are not searched.
    _keepsRowOrder: function(spec) {
        return (function walk(x) {
            if (!x || typeof x !== 'object') return false;
            if (Array.isArray(x)) return x.some(walk);
            if (Object.prototype.hasOwnProperty.call(x, 'sort') && x.sort === null) return true;
            return Object.keys(x).some(function(k) {
                return k !== 'data' && k !== 'datasets' && k !== 'values' && walk(x[k]);
            });
        })(spec);
    },

    // A coloured lineribbon/ribbon draws each colour group as its own
    // layers — bands, then line, tagged `_lr_group` — so the groups paint
    // in order (`_ribbon_to_vl`); an empty first render has the
    // `_lr_proto` template layers instead. Rows that bring a group with no
    // layers would not be drawn, so re-embed with layers for the groups of
    // the rows. Returns whether it did. Such layers read the plot's
    // top-level rows, the `source_0` dataset (or the name a page gave it).
    _regroupRibbons: function(id, name) {
        var cur = this._cur[id];
        if (!cur || name !== this._topDataset(cur.spec)) return false;
        var rows = this._currentRows(id, name);
        var spec = this._withRibbonGroups(cur.spec, rows);
        if (!spec) { this._warnUngrownRibbons(id, cur.spec, rows); return false; }
        // A re-facet's re-embed keeps the true original (remapEncoding).
        var orig = this._origSpecs[id], remapped = !!this._mappings[id];
        this._embed(id, spec, this._embedOpts[id], true);
        if (remapped) this._origSpecs[id] = orig;
        return true;
    },
    // A layered ribbon whose rows are not the plot's top-level data (the
    // second of two ribbons: `layers_to_vl` hoists only one shared table)
    // keeps its group layers each with its own copy of the rows, which a
    // data change cannot extend: say so when the rows bring a group it lacks.
    _warnUngrownRibbons: function(id, spec, rows) {
        var self = this, host = spec && spec.spec && Array.isArray(spec.spec.layer) ? spec.spec : spec;
        var have = {}, missing = [];
        ((host && host.layer) || []).forEach(function(l) {
            if (!l || !l._lr_layer || !l.data || l._lr_group === undefined ||
                !l.encoding || !l.encoding.color || typeof l.encoding.color.field !== 'string') return;
            var f = l.encoding.color.field;
            (have[f] = have[f] || {})[JSON.stringify(l._lr_group)] = true;
        });
        Object.keys(have).forEach(function(f) {
            self._rowGroups(rows, f).forEach(function(g) {
                if (!have[f][JSON.stringify(g)]) missing.push(g);
            });
        });
        if (missing.length) console.warn('AoV: the rows for plot "' + id + '" bring colour group(s) ' +
            missing.join(', ') + ' that its layered lineribbon/ribbon has no layers for, so they are ' +
            'not drawn there. Send update_spec(id, spec) when a group first appears in a ribbon ' +
            'layered with other layers.');
    },
    _isRibbonGroupLayer: function(l) {
        return !!(l && l._lr_layer && !l.data && (l._lr_group !== undefined || l._lr_proto) &&
            l.encoding && l.encoding.color && typeof l.encoding.color.field === 'string');
    },
    // The runs of consecutive group layers of one colour field in `layers`.
    _ribbonRuns: function(layers) {
        var runs = [], i = 0;
        while (i < layers.length) {
            if (!this._isRibbonGroupLayer(layers[i])) { i++; continue; }
            var field = layers[i].encoding.color.field, j = i;
            while (j < layers.length && this._isRibbonGroupLayer(layers[j]) &&
                layers[j].encoding.color.field === field) j++;
            runs.push({start: i, end: j, field: field});
            i = j;
        }
        return runs;
    },
    // The colour groups of `rows` in `field`, in the order the server
    // emits group layers: sorted, or the rows' own order when the colour
    // is `presorted` (`keepOrder`: its encoding's `sort` is null).
    _rowGroups: function(rows, field, keepOrder) {
        field = this._fieldName(field);
        var seen = {}, groups = [];
        rows.forEach(function(r) {
            var v = r && r[field];
            if (v === undefined || v === null) return;
            var k = JSON.stringify(v);
            if (!seen[k]) { seen[k] = true; groups.push(v); }
        });
        if (keepOrder) return groups;
        return groups.sort(function(a, b) {
            if (typeof a === 'number' && typeof b === 'number') return a - b;
            a = String(a); b = String(b);
            return a < b ? -1 : a > b ? 1 : 0;
        });
    },
    // `spec` (a copy) with each ribbon's group layers rebuilt for the
    // groups of `rows`, or null when every group of `rows` already has
    // its layers. Existing groups keep their layers; a new group's layers
    // copy another group's (or the prototype layers) with its own filter.
    _withRibbonGroups: function(spec, rows) {
        var self = this;
        if (!spec || !spec.data || !Array.isArray(spec.data.values) || !rows.length) return null;
        var lacking = function(s) {
            var host = s.spec && Array.isArray(s.spec.layer) ? s.spec : s;
            var layers = Array.isArray(host.layer) ? host.layer : [];
            return self._ribbonRuns(layers).some(function(run) {
                var have = {};
                layers.slice(run.start, run.end).forEach(function(l) {
                    if (l._lr_group !== undefined) have[JSON.stringify(l._lr_group)] = true;
                });
                return self._rowGroups(rows, run.field).some(function(g) { return !have[JSON.stringify(g)]; });
            });
        };
        if (!lacking(spec)) return null;
        var out = this._cloneSpec(spec, false);
        this._stripLegendSelections(out);
        var host = out.spec && Array.isArray(out.spec.layer) ? out.spec : out;
        var layers = host.layer, result = [], at = 0;
        this._ribbonRuns(layers).forEach(function(run) {
            result = result.concat(layers.slice(at, run.start));
            at = run.end;
            var runLayers = layers.slice(run.start, run.end), byGroup = {}, proto = [];
            runLayers.forEach(function(l) {
                if (l._lr_proto) { proto.push(l); return; }
                var k = JSON.stringify(l._lr_group);
                (byGroup[k] = byGroup[k] || []).push(l);
            });
            if (!proto.length) proto = byGroup[JSON.stringify(runLayers[0]._lr_group)];
            var prefix = 'datum[' + JSON.stringify(self._fieldName(run.field)) + '] === ';
            proto = proto.map(function(l) {
                var c = JSON.parse(JSON.stringify(l));
                delete c.params; delete c._lr_group; delete c._lr_proto;
                c.transform = (c.transform || []).filter(function(t) {
                    return !(t && typeof t.filter === 'string' && t.filter.indexOf(prefix) === 0);
                });
                return c;
            });
            // Painted by kind, as `_ribbonGroupLayers`: each group's i-th
            // layer (its own, or a new group's copy) for every group, then
            // the (i+1)-th.
            var keepOrder = runLayers[0].encoding.color.sort === null;
            var groups = self._rowGroups(rows, run.field, keepOrder), own = groups.map(function(g) {
                return byGroup[JSON.stringify(g)] || self._ribbonGroupLayers(proto, run.field, [g]);
            });
            var next = [];
            proto.forEach(function(_, i) {
                own.forEach(function(gl) { next.push(gl[i]); });
            });
            // Parameters (the zoom/pan binding) of layers that are dropped —
            // the prototype layers, a group the rows no longer carry — move
            // to the run's first layer.
            runLayers.forEach(function(l) {
                if (!l.params || next.indexOf(l) !== -1) return;
                next[0].params = (next[0].params || []).concat(l.params);
            });
            result = result.concat(next);
        });
        host.layer = result.concat(layers.slice(at));
        return out;
    },
    // The colour groups' layers (`proto`: bands, then line) for `groups`,
    // each copy filtered to its group and tagged `_lr_group`. They paint by
    // kind, as the server emits them (`_ribbon_to_vl`): every group's copy
    // of `proto[0]` (the outer band), then of `proto[1]`, …, so no group's
    // band covers another group's median line.
    _ribbonGroupLayers: function(proto, field, groups) {
        field = this._fieldName(field);
        var out = [];
        proto.forEach(function(tl) {
            groups.forEach(function(g) {
                var expr = 'datum[' + JSON.stringify(field) + '] === ' + JSON.stringify(g);
                var gl = JSON.parse(JSON.stringify(tl));
                gl.transform = (gl.transform || []).concat([{filter: expr}]);
                gl._lr_layer = true;
                gl._lr_group = g;
                out.push(gl);
            });
        });
        return out;
    },

    // Raw rows can only replace raw rows. A dataset AoV lowered server-side
    // (an interval/ribbon summary, a merged multi-layer dataset with its
    // `__src` filters, picker combo columns) carries fields raw rows lack:
    // inserting them would place or select no mark and blank the figure
    // without an error. Refuse, loudly, when the new rows lack a field
    // that places or selects marks and that the current rows carry.
    _refuseRawRows: function(fn, id, view, name, rows) {
        var current;
        try { current = view.data(name); } catch (e) { return false; }
        if (!current || !current.length || !rows || !rows.length) return false;
        var have = this._rowKeys(rows), had = this._rowKeys(current);
        var read = this._placementFields((this._cur[id] || {}).spec);
        var missing = Object.keys(had).filter(function(k) { return !have[k] && read[k]; });
        if (!missing.length) return false;
        console.error('AoV.' + fn + ': the rows for plot "' + id + '" lack ' + missing.join(', ') +
            ', which place or select its marks in dataset "' + name + '". That dataset was lowered ' +
            'by AoV (an interval/ribbon summary, a merged multi-layer dataset or picker combo ' +
            'columns), so raw rows cannot replace it: send update_spec(id, spec) instead (with ' +
            'auto_remap=... for a picker plot), which re-lowers the new data. Data left unchanged.');
        return true;
    },
    _rowKeys: function(rows) {
        var keys = {};
        rows.forEach(function(r) {
            if (r && typeof r === 'object') Object.keys(r).forEach(function(k) { keys[k] = true; });
        });
        return keys;
    },
    // Fields that place or select a Vega-Lite spec's marks: positional and
    // facet channel fields (encodings and facet operators) and the fields
    // a `filter` transform tests (`datum.x` / `datum["x"]` in an
    // expression, or a predicate's `field`). A row lacking one is not
    // drawn, or lands in a null panel; a row lacking only e.g. its colour
    // field — or a field a colour/opacity condition tests — still draws.
    _PLACEMENT_CHANNELS: ['x', 'y', 'x2', 'y2', 'theta', 'theta2', 'radius', 'radius2',
        'latitude', 'longitude', 'latitude2', 'longitude2', 'row', 'column', 'facet'],
    _placementFields: function(spec) {
        var out = {}, channels = this._PLACEMENT_CHANNELS, self = this;
        function take(def) {
            (Array.isArray(def) ? def : [def]).forEach(function(d) {
                if (d && typeof d === 'object' && typeof d.field === 'string') out[self._fieldName(d.field)] = true;
            });
        }
        function expressionFields(node) {
            if (!node || typeof node !== 'object') return;
            if (node.type === 'MemberExpression' && node.object.type === 'Identifier' && node.object.name === 'datum') {
                var p = node.property;
                if (!node.computed && p.type === 'Identifier') out[p.name] = true;
                else if (node.computed && p.type === 'Literal' && typeof p.value === 'string') out[p.value] = true;
            }
            Object.keys(node).forEach(function(k) {
                var v = node[k];
                if (Array.isArray(v)) v.forEach(expressionFields);
                else if (v && typeof v === 'object') expressionFields(v);
            });
        }
        (function walk(v, key, inFilter) {
            if (typeof v === 'string') {
                if (!inFilter) return;
                // Vega's parser decodes quoted keys, including quotes and
                // backslashes, just as the filter that draws the rows does.
                try { expressionFields(vega.parseExpression(v)); } catch (err) { /* not an expression */ }
            } else if (Array.isArray(v)) {
                v.forEach(function(x) { walk(x, key, inFilter); });
            } else if (v && typeof v === 'object') {
                if (key === 'encoding' || key === 'facet') {
                    channels.forEach(function(ch) { if (v[ch]) take(v[ch]); });
                    if (key === 'facet') take(v);
                }
                if (inFilter) take(v);
                if (v.loess) take([{field: v.loess}, {field: v.on}]);
                Object.keys(v).forEach(function(k) {
                    if (k === 'values' && Array.isArray(v[k])) return;  // inline rows
                    walk(v[k], k, inFilter || k === 'filter');
                });
            }
        })(spec);
        return out;
    },

    // Refresh a plot from a newly lowered spec (`update_spec`), keeping the
    // reader's state. The picker's current channel assignment is re-applied
    // to the new spec. When the result differs from the embedded spec only
    // in inline data, listed axis tick values and fixed two-number scale
    // domains, the view's datasets, tick lists and domains are swapped in
    // place, so zoom/pan,
    // legend selection and the canvas survive; any structural change
    // (panels, layers, encodings, size) re-embeds in place.
    updateSpec: function(id, spec, opts) {
        var self = this, el = self._plotElement(id);
        // Not embedded into this element yet (a first render, or a fresh
        // element from an htmx swap): an ordinary embed.
        if (el && self._els[id] !== el) return self.embed(id, spec, opts);
        self.whenReady(id, function(view) {
            var now = self._elOf(id);
            // Sent while no element had this id: apply to the plot that
            // has since embedded under it (as appendData/updateData do).
            if (!el) { if (now) self.updateSpec(id, spec, opts); return; }
            // Removed, or replaced by a fresh render, meanwhile.
            if (now !== el || self._els[id] !== el) return;
            var p = self._preparedUpdate(id, spec), cur = self._cur[id];
            if (self._sameStructure(id, p.prepared) && self._swapData(id, view, p.prepared)) {
                cur.spec = p.prepared;
                delete self._liveRows[id];
                // The swap brought the initial keys' rows back.
                delete self._keyedShown[id];
                self._showSelect(id);
                self._ribbonViewControls(id, el);
                self._intervalControls(id, el, cur.spec);
            } else {
                self._embed(id, p.shown, opts, false);
            }
            self._origSpecs[id] = p.pristine;
            self._dataChanged(id);
        });
    },
    // A new spec of plot `id` as the reader would see it: `pristine`, the
    // spec as sent (with the Ribbons | Intervals drawing the reader chose);
    // `shown`, with the picker's current channel assignment; `prepared`, a
    // copy of `shown` ready to compare and swap in.
    _preparedUpdate: function(id, spec) {
        var self = this;
        // A ribbon keeps the drawing the reader chose.
        var drawn = self._takeRibbonViews(id, spec, true);
        var pristine = self._cloneSpec(drawn, true);
        self._refreshLegendSelections(pristine);
        self._broadcastCrossSource(pristine);
        var shown = pristine;
        if (self._mappings[id]) {
            // The picker builds combo columns from the stored original.
            self._origSpecs[id] = pristine;
            var mapping = self._pickers[id] ? self._pickers[id]() : self._mappings[id];
            shown = (mapping && self._remappedSpec(id, mapping)) || pristine;
        }
        var prepared = shown === pristine ? pristine : self._cloneSpec(shown, false);
        if (shown !== pristine) {
            self._refreshLegendSelections(prepared);
            self._broadcastCrossSource(prepared);
        }
        return {pristine: pristine, shown: shown, prepared: prepared};
    },
    // Whether `prepared` differs from what plot `id` shows only in its
    // inline rows, the tick values its axes list and the two numbers its
    // scales fix as their domains, so they can be swapped into its view. A
    // framed plot's fixed domains come from all its rows, and a dropped
    // empty legend comes back only on an embed: both re-embed.
    _sameStructure: function(id, prepared) {
        var cur = this._cur[id];
        return !!cur && !this._droppedLegends[id] && !this._framed(prepared) && !this._framed(cur.spec) &&
            this._structureKey(prepared) === this._structureKey(cur.spec);
    },

    // A spec's JSON with its inline data rows, its listed tick values, its
    // fixed two-number scale domains and its interval dodge's step blanked:
    // equal keys mean two specs compile to the same dataflow, differing only
    // in the rows, in tick lists, in those domains and in the dodge step,
    // which the view holds in signals (_bindTicks, _bindDomains, _bindDodge).
    _structureKey: function(spec) {
        var self = this, dx = spec && spec._aov && spec._aov.dodgeX;
        var dodged = self._dodgeStep(dx) !== undefined;
        return JSON.stringify(spec, function(k, v) {
            if (k === 'data' && v && typeof v === 'object' && Array.isArray(v.values)) {
                var shape = Object.assign({}, v);
                shape.values = null;
                return shape;
            }
            if (k === 'datasets' && v && typeof v === 'object') return Object.keys(v).sort();
            if (k === 'encoding' && v && typeof v === 'object' && !Array.isArray(v)) {
                return self._domainsBlanked(self._ticksBlanked(v));
            }
            // The recipe's field, groups and scale stay: with them, the
            // expression depends on the step alone.
            if (dodged && v === dx) return Object.assign({}, v, {span: null});
            if (dodged && v && typeof v === 'object' && v.as === dx.as && typeof v.calculate === 'string') {
                return Object.assign({}, v, {calculate: null});
            }
            return v;
        });
    },
    // An encoding whose axes that list their tick values are written without
    // them, and without the tick count beside them.
    _ticksBlanked: function(enc) {
        var self = this, out = null;
        Object.keys(enc).forEach(function(ch) {
            var def = enc[ch], ax = def && typeof def === 'object' ? def.axis : null;
            if (!ax || typeof ax !== 'object' || !self._listsTicks(ax.values)) return;
            var blank = Object.assign({}, ax, {values: null});
            if (typeof blank.tickCount === 'number') blank.tickCount = null;
            out = out || Object.assign({}, enc);
            out[ch] = Object.assign({}, def, {axis: blank});
        });
        return out || enc;
    },
    // An encoding whose scales that fix their domain as two numbers are
    // written without it. The compiled scale holds it in a signal only when
    // it is continuous (_bindDomains); any other such domain that changed
    // fails the swap (_swappedDomains), which then re-embeds.
    _domainsBlanked: function(enc) {
        var self = this, out = null;
        Object.keys(enc).forEach(function(ch) {
            var def = enc[ch], sc = def && typeof def === 'object' ? def.scale : null;
            if (!sc || typeof sc !== 'object' || !self._twoNumbers(sc.domain)) return;
            out = out || Object.assign({}, enc);
            out[ch] = Object.assign({}, def, {scale: Object.assign({}, sc, {domain: null})});
        });
        return out || enc;
    },
    _twoNumbers: function(d) {
        return Array.isArray(d) && d.length === 2 && d.every(function(v) { return typeof v === 'number' && isFinite(v); });
    },
    // A tick list written out: numbers, strings, booleans or Vega-Lite
    // DateTime objects, not a list a signal or an expression computes.
    _listsTicks: function(values) {
        return Array.isArray(values) && values.every(function(v) {
            return v === null || typeof v !== 'object' || (!('signal' in v) && !('expr' in v));
        });
    },

    // --- Listed tick values follow the rows ---
    // An axis that lists its tick values (`config(encoding=(; x=(; axis=(;
    // values=…))))`, or the 1-2-5 values the lowering lists on a log axis)
    // often lists values its rows hold, such as the doses a figure draws plus
    // the dose a marker shows. Written into the compiled axes, a new list
    // would make every new spec with other rows structural: an embed, which
    // resets zoom and redraws. So each embed holds a scale's list, and the
    // tick count beside it, in signals of the view (`aov_ticks_<scale>`,
    // `aov_tick_count_<scale>`) that its axes read, and a swap of rows
    // (`update_spec`, a same-id swap) sets them to the new spec's list.

    // Per scale of a compiled spec, the tick lists its axes write out: `raw`,
    // as written, in walk order, and `ticks`, the values and count all of
    // the scale's axes share (an axis and its grid twin, or every panel's
    // axis on a shared scale) as a signal holds them; null when the axes
    // differ or a value cannot be read.
    _axisTicks: function(vg) {
        var self = this, out = {};
        (function walk(g) {
            (g.axes || []).forEach(function(a) {
                if (!Array.isArray(a.values)) return;
                var s = String(a.scale), e = out[s] = out[s] || {raw: [], ticks: undefined};
                e.raw.push(JSON.stringify([a.values, a.tickCount]));
                var values = self._tickValues(a.values);
                var t = values && {values: values, count: typeof a.tickCount === 'number' ? a.tickCount : undefined};
                if (e.ticks === undefined) e.ticks = t;
                else if (!t || !e.ticks || JSON.stringify(t) !== JSON.stringify(e.ticks)) e.ticks = null;
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg || {});
        return out;
    },
    // The values of a compiled tick list: numbers, strings and booleans as
    // written, and the `datetime(…)` / `utc(…)` calls Vega-Lite writes for
    // dates, evaluated as Vega's expressions evaluate them (`new Date(…)`,
    // `Date.UTC(…)`). null when a value is anything else.
    _tickValues: function(values) {
        var out = [];
        for (var i = 0; i < values.length; i++) {
            var v = values[i];
            if (v === null || typeof v !== 'object') { out.push(v); continue; }
            var m = typeof v.signal === 'string' && /^\s*(datetime|utc)\s*\(([^()]*)\)\s*$/.exec(v.signal);
            if (!m) return null;
            var args;
            try { args = JSON.parse('[' + m[2] + ']'); } catch (e) { return null; }
            if (!args.length || !args.every(function(a) { return typeof a === 'number' || typeof a === 'string'; })) return null;
            out.push(m[1] === 'utc' ? Date.UTC.apply(null, args) : Reflect.construct(Date, args));
        }
        return out;
    },
    _tickSignals: function(scale) {
        var s = String(scale).replace(/\W/g, '_');
        return {values: 'aov_ticks_' + s, count: 'aov_tick_count_' + s};
    },
    // At embed (_withLiveRows): every scale whose axes share one readable
    // tick list holds it in signals, which those axes read.
    _bindTicks: function(vg) {
        if (!vg) return vg;
        var self = this, lists = self._axisTicks(vg), bound = {};
        Object.keys(lists).forEach(function(scale) {
            var t = lists[scale].ticks;
            if (!t) return;
            var n = bound[scale] = self._tickSignals(scale);
            vg.signals = vg.signals || [];
            vg.signals.push({name: n.values, value: t.values});
            if (t.count !== undefined) vg.signals.push({name: n.count, value: t.count});
        });
        (function walk(g) {
            (g.axes || []).forEach(function(a) {
                var n = bound[a.scale];
                if (!n || !Array.isArray(a.values)) return;
                a.values = {signal: n.values};
                if (typeof a.tickCount === 'number') a.tickCount = {signal: n.count};
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
        return vg;
    },
    // The new compiled spec `vg`'s tick lists as a swap into plot `id`'s
    // view sets them: [signal, value] pairs. null when the view cannot show
    // them without an embed: a list its axes hold as written that changed,
    // or a list or count it holds no signal for.
    _swappedTicks: function(id, view, vg) {
        var self = this, lists = self._axisTicks(vg), sets = [];
        var held = self._results[id] && self._results[id].vgSpec;
        var written = held ? self._axisTicks(held) : {};
        var has = function(name) { try { view.signal(name); return true; } catch (e) { return false; } };
        var ok = Object.keys(lists).every(function(scale) {
            var t = lists[scale].ticks, n = self._tickSignals(scale);
            if (!has(n.values)) {
                return !!written[scale] && JSON.stringify(written[scale].raw) === JSON.stringify(lists[scale].raw);
            }
            if (!t || (t.count !== undefined) !== has(n.count)) return false;
            sets.push([n.values, t.values]);
            if (t.count !== undefined) sets.push([n.count, t.count]);
            return true;
        });
        return ok ? sets : null;
    },

    // --- Fixed scale domains follow the rows ---
    // A figure often fixes a scale's domain from its own rows, such as a
    // clamped log axis cut a number of decades below the highest value it
    // draws (`scales(Y = (; scale = log10, domain = (lo, hi), clamp = true))`).
    // Written into the compiled scale, a new domain would make every new
    // spec with other rows structural: an embed, which resets zoom and the
    // legend selection and redraws. So each embed holds a continuous scale's
    // domain of two numbers in a signal of the view (`aov_domain_<scale>`)
    // that the scale reads, and a swap of rows sets it to the new spec's
    // domain. The reader's zoom (`domainRaw`) still takes precedence.
    _DOMAIN_SCALES: ['linear', 'log', 'pow', 'sqrt', 'symlog', 'time', 'utc'],
    _domainSignal: function(scale) {
        return 'aov_domain_' + String(scale).replace(/\W/g, '_');
    },
    // Whether a compiled scale's domain is one the figure states: a literal
    // list, or one such list that _bindDomains moved into a signal.
    _statedDomain: function(d) {
        return Array.isArray(d) || !!(d && typeof d.signal === 'string' && d.signal.indexOf('aov_domain_') === 0);
    },
    // Per scale of a compiled spec, its domains: `raw`, as written, in walk
    // order, and `fixed`, the two numbers every definition of a continuous
    // scale of that name writes; null when they differ or a domain is
    // anything else.
    _scaleDomains: function(vg) {
        var self = this, out = {};
        (function walk(g) {
            (g.scales || []).forEach(function(s) {
                var e = out[s.name] = out[s.name] || {raw: [], fixed: undefined};
                e.raw.push(JSON.stringify(s.domain === undefined ? null : s.domain));
                var d = self._DOMAIN_SCALES.indexOf(s.type || 'linear') !== -1 && self._twoNumbers(s.domain) ?
                    s.domain.slice() : null;
                if (e.fixed === undefined) e.fixed = d;
                else if (!d || !e.fixed || d[0] !== e.fixed[0] || d[1] !== e.fixed[1]) e.fixed = null;
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg || {});
        return out;
    },
    // At embed (_withLiveRows), after every patch that reads a literal
    // domain: each such scale holds its domain in a signal it reads.
    _bindDomains: function(vg) {
        if (!vg) return vg;
        var self = this, lists = self._scaleDomains(vg), bound = {};
        Object.keys(lists).forEach(function(scale) {
            var d = lists[scale].fixed;
            if (!d) return;
            var n = bound[scale] = self._domainSignal(scale);
            vg.signals = vg.signals || [];
            vg.signals.push({name: n, value: d});
        });
        (function walk(g) {
            (g.scales || []).forEach(function(s) { if (bound[s.name]) s.domain = {signal: bound[s.name]}; });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
        return vg;
    },
    // The new compiled spec `vg`'s fixed domains as a swap into plot `id`'s
    // view sets them: [signal, value] pairs. null when the view cannot show
    // them without an embed: a domain its scales hold as written that
    // changed, or a held domain the new spec does not fix as two numbers.
    _swappedDomains: function(id, view, vg) {
        var self = this, lists = self._scaleDomains(vg), sets = [];
        var held = self._results[id] && self._results[id].vgSpec;
        var written = held ? self._scaleDomains(held) : {};
        var has = function(name) { try { view.signal(name); return true; } catch (e) { return false; } };
        var ok = Object.keys(lists).every(function(scale) {
            var n = self._domainSignal(scale), d = lists[scale].fixed;
            if (!has(n)) {
                return !!written[scale] && JSON.stringify(written[scale].raw) === JSON.stringify(lists[scale].raw);
            }
            if (!d) return false;
            sets.push([n, d]);
            return true;
        });
        return ok ? sets : null;
    },

    _primitiveTicks: function(vals) {
        if (!Array.isArray(vals)) return false;
        for (var i = 0; i < vals.length; i++) {
            if (vals[i] !== null && typeof vals[i] === 'object') return false;
        }
        return true;
    },
    // Visit the parts omitted from _structureKey in a stable order, once per
    // spec. Keep inline tables by reference and never descend into their rows.
    _swapInputs: function(spec) {
        var self = this, slots = [], ticks = [], domains = [];
        (function walk(v) {
            if (!v || typeof v !== 'object') return;
            if (Array.isArray(v)) {
                for (var i = 0; i < v.length; i++) walk(v[i]);
                return;
            }
            var keys = Object.keys(v).sort();
            for (var i = 0; i < keys.length; i++) {
                var k = keys[i], x = v[k];
                if (k === '_aov' || k === '_aovSummary') continue;
                if (k === 'data' && x && !Array.isArray(x) && Array.isArray(x.values)) {
                    slots.push(x.values);
                    continue;
                }
                if (k === 'datasets' && x && typeof x === 'object' && !Array.isArray(x)) {
                    Object.keys(x).sort().forEach(function(name) {
                        if (Array.isArray(x[name])) slots.push(x[name]);
                    });
                    continue;
                }
                if (k === 'encoding' && x && typeof x === 'object' && !Array.isArray(x)) {
                    var chs = Object.keys(x).sort();
                    for (var j = 0; j < chs.length; j++) {
                        var ch = chs[j], def = x[ch];
                        if (!def || typeof def !== 'object') continue;
                        var ax = def.axis;
                        if (ax && typeof ax === 'object' && self._listsTicks(ax.values)) {
                            var cnt = typeof ax.tickCount === 'number' ? ax.tickCount :
                                (ax.tickCount === undefined ?
                                    ((ch === 'x' || ch === 'y') ? self._listedCount(ax.values) : undefined) :
                                    '__non_numeric__');
                            ticks.push({values: ax.values, count: cnt});
                        }
                        var sc = def.scale;
                        if (sc && typeof sc === 'object' && self._twoNumbers(sc.domain)) {
                            domains.push(sc.domain);
                        }
                    }
                }
                walk(x);
            }
        })(spec);
        return {slots: slots, ticks: ticks, domains: domains};
    },
    // Reduce a compiled legend scale's domain emptiness test (`_legendDomainEmpty`)
    // to the inline root dataset names that must all be empty for the legend
    // to become empty: returns `true` (always empty), `false` (never empty), or
    // an array of dataset names (empty iff every named dataset has 0 rows).
    _legendEmptyDeps: function(vg, domainSpec) {
        var self = this;
        if (Array.isArray(domainSpec)) return domainSpec.length === 0;
        if (domainSpec && domainSpec.fields) {
            var deps = [], fields = domainSpec.fields || [];
            for (var i = 0; i < fields.length; i++) {
                var sub = self._legendEmptyDeps(vg, fields[i]);
                if (sub === false) return false;
                if (Array.isArray(sub)) {
                    for (var j = 0; j < sub.length; j++) {
                        if (deps.indexOf(sub[j]) === -1) deps.push(sub[j]);
                    }
                }
            }
            return deps.length ? deps : true;
        }
        if (domainSpec && domainSpec.data) {
            var ds = (vg.data || []).find(function(d) { return d.name === domainSpec.data; });
            while (ds) {
                if (Array.isArray(ds.values)) return [ds.name];
                if (ds.values) return ds.values.length === 0;
                if (!ds.source) return false;
                ds = (vg.data || []).find(function(d) { return d.name === ds.source; });
            }
        }
        return false;
    },
    // Vega-Lite can coalesce equal inline tables. Use its own comparison,
    // independent of row count and object key order. Only index by content
    // when several sources have the requested length. A hash can narrow the
    // search but never proves equality: ties (e.g. distinct named sources)
    // and collisions leave the mapping to the compiler.
    _mergedSlots: function(slots, primary, missing) {
        var byLength = new Map(), merged = [];
        primary.forEach(function(i) {
            var n = slots[i].length;
            if (!byLength.has(n)) byLength.set(n, []);
            byLength.get(n).push(i);
        });
        for (var i of missing) {
            var rows = slots[i], candidates = byLength.get(rows.length);
            if (!candidates) return null;
            if (Array.isArray(candidates) && candidates.length > 1) {
                var index = new Map();
                candidates.forEach(function(j) {
                    var key = vegaLite.hash(slots[j]);
                    index.set(key, index.has(key) ? null : j);
                });
                byLength.set(rows.length, index);
                candidates = index;
            }
            var j = Array.isArray(candidates) ? candidates[0] : candidates.get(vegaLite.hash(rows));
            if (j == null || !vegaLite.deepEqual(rows, slots[j])) return null;
            merged.push({slot: i, primary: j});
        }
        return merged;
    },
    // Capture the embed-time mapping from `curSpec`'s inline data slots to the
    // compiled Vega datasets, plus legend-emptiness checks and any lone bound
    // continuous-domain signal, so `_swapData` can swap rows without calling
    // `vegaLite.compile` again. Returns null (fail-closed -> compile fallback)
    // whenever the mapping is not exact.
    _buildSwapPlan: function(id, curSpec, vg) {
        var self = this;
        if (!curSpec || !vg) return null;
        if (self._framed(curSpec)) return null;
        if (typeof (self._embedOpts[id] || {}).patch === 'function') return null;
        var blanked = self._swapInputs(curSpec), slots = blanked.slots;
        var vgSources = (vg.data || []).filter(function(d) { return Array.isArray(d.values); });
        var slotForSource = new Array(vgSources.length), byRows = new Map(), missing = [];
        vgSources.forEach(function(d, i) { byRows.set(d.values, i); });
        if (byRows.size !== vgSources.length) return null;
        slots.forEach(function(rows, i) {
            if (byRows.has(rows)) {
                slotForSource[byRows.get(rows)] = i;
                byRows.delete(rows);
            } else missing.push(i);
        });
        if (byRows.size) return null;
        var merged = missing.length ? self._mergedSlots(slots, slotForSource, missing) : [];
        if (!merged) return null;
        var sources = vgSources.map(function(d, i) {
            return {name: d.name, format: d.format || null, slot: slotForSource[i]};
        });
        var scales = {};
        (vg.scales || []).forEach(function(s) { scales[s.name] = s; });
        var legendChecks = [];
        (vg.legends || []).forEach(function(L) {
            ['fill', 'stroke', 'shape', 'size', 'opacity', 'fontWeight'].forEach(function(prop) {
                var sc = L[prop] && scales[L[prop]];
                if (!sc) return;
                var dep = self._legendEmptyDeps(vg, sc.domain);
                if (dep !== false) legendChecks.push(dep);
            });
        });
        var singleTicks = null;
        var tickLists = self._axisTicks(vg), tickScales = Object.keys(tickLists);
        if (tickScales.length === 1 && tickLists[tickScales[0]].ticks) {
            var tScale = tickScales[0], tInfo = tickLists[tScale].ticks;
            var wantTickKey = JSON.stringify([tInfo.values, tInfo.count === undefined ? null : tInfo.count]);
            if (blanked.ticks.length && blanked.ticks.every(function(entry) {
                return self._primitiveTicks(entry.values) &&
                    JSON.stringify([entry.values, entry.count === undefined ? null : entry.count]) === wantTickKey;
            })) {
                var tSigs = self._tickSignals(tScale);
                singleTicks = {values: tSigs.values, count: tInfo.count !== undefined ? tSigs.count : null};
            }
        }
        var singleDomain = null;
        var domLists = self._scaleDomains(vg);
        var boundScales = Object.keys(domLists).filter(function(k) { return !!domLists[k].fixed; });
        if (boundScales.length === 1) {
            var only = boundScales[0], fixed = domLists[only].fixed, otherTwoNum = false;
            (function walk(g) {
                (g.scales || []).forEach(function(s) {
                    if (s.name !== only && self._twoNumbers(s.domain)) otherTwoNum = true;
                });
                (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
            })(vg);
            if (!otherTwoNum) {
                var specDoms = blanked.domains;
                if (specDoms.length && specDoms.every(function(d) { return d[0] === fixed[0] && d[1] === fixed[1]; })) {
                    singleDomain = self._domainSignal(only);
                }
            }
        }
        return {
            slotCount: slots.length,
            sources: sources,
            merged: merged,
            legendChecks: legendChecks,
            singleTicks: singleTicks,
            singleDomain: singleDomain
        };
    },
    // Resolve `_swapData`'s datasets and signal updates from the cached
    // embed-time swap plan without running `vegaLite.compile`. Returns:
    // - `false` when a legend would be left with an empty domain (caller re-embeds),
    // - `{sources, signals}` when the swap can proceed directly,
    // - `null` to fall back to `vegaLite.compile`.
    _planSwap: function(id, view, spec, plan) {
        var self = this, cur = self._cur[id];
        if (!cur || !cur.spec) return null;
        var now = self._swapInputs(spec), slots = now.slots;
        if (slots.length !== plan.slotCount) return null;
        for (var i = 0; i < plan.merged.length; i++) {
            var m = plan.merged[i], a = slots[m.slot], b = slots[m.primary];
            if (!vegaLite.deepEqual(a, b)) return null;
        }
        if (plan.legendChecks.length) {
            var emptyByName = {};
            for (var i = 0; i < plan.sources.length; i++) {
                var src = plan.sources[i];
                emptyByName[src.name] = slots[src.slot].length === 0;
            }
            for (var i = 0; i < plan.legendChecks.length; i++) {
                var dep = plan.legendChecks[i];
                if (dep === true || (Array.isArray(dep) && dep.every(function(n) { return !!emptyByName[n]; }))) {
                    return false;
                }
            }
        }
        var prev = self._swapInputs(cur.spec);
        var signals = [];
        if (JSON.stringify(now.ticks) !== JSON.stringify(prev.ticks)) {
            if (!plan.singleTicks || !now.ticks.length) return null;
            var t0 = now.ticks[0];
            if (!self._primitiveTicks(t0.values)) return null;
            if (typeof t0.count === 'string') return null;
            if ((t0.count !== undefined) !== !!plan.singleTicks.count) return null;
            var t0Key = JSON.stringify([t0.values, t0.count === undefined ? null : t0.count]);
            for (var i = 1; i < now.ticks.length; i++) {
                if (!self._primitiveTicks(now.ticks[i].values) ||
                    JSON.stringify([now.ticks[i].values, now.ticks[i].count === undefined ? null : now.ticks[i].count]) !== t0Key) {
                    return null;
                }
            }
            try {
                view.signal(plan.singleTicks.values);
                if (plan.singleTicks.count) view.signal(plan.singleTicks.count);
            } catch (e) { return null; }
            signals.push([plan.singleTicks.values, t0.values.slice()]);
            if (plan.singleTicks.count) signals.push([plan.singleTicks.count, t0.count]);
        }
        var domChanged = now.domains.length !== prev.domains.length;
        if (!domChanged) {
            for (var i = 0; i < now.domains.length; i++) {
                if (now.domains[i][0] !== prev.domains[i][0] || now.domains[i][1] !== prev.domains[i][1]) {
                    domChanged = true;
                    break;
                }
            }
        }
        if (domChanged) {
            if (!plan.singleDomain || !now.domains.length) return null;
            var d0 = now.domains[0];
            for (var i = 1; i < now.domains.length; i++) {
                if (now.domains[i][0] !== d0[0] || now.domains[i][1] !== d0[1]) return null;
            }
            try { view.signal(plan.singleDomain); } catch (e) { return null; }
            signals.push([plan.singleDomain, d0.slice()]);
        }
        var sources = plan.sources.map(function(s) {
            return {name: s.name, format: s.format, values: slots[s.slot]};
        });
        return {sources: sources, signals: signals};
    },

    // Insert `spec`'s inline datasets into the live view in place of its
    // current rows, its listed tick values into the view's tick signals
    // (_bindTicks) and its fixed domains into the view's domain signals
    // (_bindDomains). `spec` matches the embedded one up to data rows, tick
    // lists and those domains, so its compiled dataset names are the view's.
    // Returns false (the caller then re-embeds) when that cannot be
    // established or a legend would be left with an empty domain (handled by
    // the embed-time legend drop).
    _swapData: function(id, view, spec) {
        var self = this, plan = self._swapPlans[id];
        var fast = plan ? self._planSwap(id, view, spec, plan) : null;
        if (fast === false) return false;
        var sources, ticks;
        if (fast) {
            sources = fast.sources;
            ticks = fast.signals;
        } else {
            var vg, opts = self._embedOpts[id] || {};
            try {
                // Each listing axis states its tick count, and an authored y
                // `nice` is marked, as in the embed's spec (_capTicks, _keptNice).
                // With the intervals filter the embed added, which can number
                // the datasets differently (_withIntervals).
                vg = vegaLite.compile(self._keptNice(self._listedTicks(self._withIntervals(id, self._cloneSpec(spec, false)))),
                    {logger: vega.logger(vega.None)}).spec;
                if (typeof opts.patch === 'function') vg = opts.patch(vg);
                self._keepFitSources(vg, spec);
            } catch (e) { return false; }
            if (self._emptyLegends(vg).length) return false;
            var swappedTicks = self._swappedTicks(id, view, vg), domains = self._swappedDomains(id, view, vg);
            if (!swappedTicks || !domains) return false;
            ticks = swappedTicks.concat(domains);
            sources = (vg.data || []).filter(function(d) { return Array.isArray(d.values); });
        }
        var step = self._dodgeStep(spec._aov && spec._aov.dodgeX);
        if (step !== undefined) {
            try { view.signal(self._DODGE_STEP); } catch (e) { return false; }
            ticks.push([self._DODGE_STEP, step]);
        }
        try { sources.forEach(function(d) { view.data(d.name); }); } catch (e) { return false; }
        ticks.forEach(function(t) { view.signal(t[0], t[1]); });
        var specRows = self._specRows[id] = self._specRows[id] || {};
        var all = function() { return true; };
        // A scale in the rows' order: emptied in a pulse of its own first (_replacement).
        if (self._keepsRowOrder(spec)) {
            sources.forEach(function(d) { view.change(d.name, vega.changeset().remove(all)); });
            view.run();
        }
        sources.forEach(function(d) {
            var input = d.format && d.format.parse ? self._copyRows(d.values) : self._freshRows(d.values);
            var rows = d.format ? vega.read(input, d.format) : input;
            specRows[d.name] = rows;
            view.change(d.name, vega.changeset().remove(all).insert(rows));
        });
        self._runRelayout(view);
        return true;
    },

    // Captioned figures render their raw-data / pretty-summary panes once,
    // on first open. After a data change, re-render the open ones and mark
    // the rest stale so they render fresh when opened.
    _dataChanged: function(id) {
        var self = this;
        self._refLabelsSoon(id);
        // An active legend zoom re-fits to the new rows; the reader's own
        // pan/zoom stays.
        if (self._legendZooms[id]) self.whenReady(id, function(view) {
            view.runAsync().then(function() { if (self.views[id] === view) self._legendZoomApply(id, false); });
        });
        self.whenReady(id, function() {
            self._syncCsvEntries(id);
            self._refreshTables(id);
        });
    },
    // The open data tables of plot `id` anew, the closed ones when opened.
    _refreshTables: function(id) {
        var self = this, sel = '[data-aov-plot-id="' + id + '"]';
        delete self._dataLinks[id];
        document.querySelectorAll('.aov-data-raw-body' + sel + ', .aov-data-pretty-body' + sel).forEach(function(body) {
            if (body.dataset.aovRendered !== '1') return;
            delete body.dataset.aovRendered;
            var details = body.closest('details');
            if (details && details.open) self._lazyRenderDataView(details,
                body.classList.contains('aov-data-raw-body') ? 'raw' : 'pretty');
        });
    },

    // Vega renders a legend whose scale domain is empty as a zero-item
    // legend group with inverted bounds; the legend layout folds those
    // bounds into the view origin, collapsing the whole canvas to 0x0
    // (observed on vega 5.33.1 / vega-lite 5.23.0). The incremental-plot
    // pattern starts from a typed-empty table, so this is the normal first
    // paint for any colored plot whose data streams in later. _withLiveRows
    // drops such legends at the compiled-spec boundary (an empty legend has
    // nothing to label), records the drop per plot, and the first data
    // change re-embeds once with live rows to restore the legend.
    _legendDomainEmpty: function(vg, domainSpec) {
        var self = this;
        if (Array.isArray(domainSpec)) return domainSpec.length === 0;
        if (domainSpec && domainSpec.fields) {
            // Multi-layer union domain: empty only when every field's
            // source dataset resolves empty.
            return (domainSpec.fields || []).every(function(f) {
                return self._legendDomainEmpty(vg, f);
            });
        }
        if (domainSpec && domainSpec.data) {
            var ds = (vg.data || []).find(function(d) { return d.name === domainSpec.data; });
            if (ds) return self._datasetEmpty(vg, ds);
        }
        return false;
    },
    _datasetEmpty: function(vg, ds) {
        if (ds.values) return ds.values.length === 0;
        if (ds.source) {
            var src = (vg.data || []).find(function(d) { return d.name === ds.source; });
            return src ? this._datasetEmpty(vg, src) : false;
        }
        return false;
    },
    _emptyLegends: function(vg) {
        var self = this;
        var scales = {};
        (vg.scales || []).forEach(function(s) { scales[s.name] = s; });
        return (vg.legends || []).filter(function(L) {
            return ['fill', 'stroke', 'shape', 'size', 'opacity', 'fontWeight'].some(function(prop) {
                var sc = L[prop] && scales[L[prop]];
                return sc && self._legendDomainEmpty(vg, sc.domain);
            });
        });
    },
    _dropEmptyLegends: function(id, vg) {
        var self = this, empty = self._emptyLegends(vg);
        var dropped = empty.length;
        vg.legends = (vg.legends || []).filter(function(L) { return empty.indexOf(L) === -1; });
        if (dropped > 0) self._droppedLegends[id] = dropped;
        else delete self._droppedLegends[id];
    },
    _maybeRestoreLegends: function(id) {
        var self = this;
        if (!self._droppedLegends[id]) return;
        delete self._droppedLegends[id];
        // keepData re-embed: the patched patch substitutes the appended
        // rows, so the legend comes back bound to the real domain. Signal
        // listeners re-attach in _embed; the view swap is invisible at
        // 60 fps (single bounded re-embed after the first data change).
        self._embed(id, self._origSpecs[id], self._embedOpts[id], true);
    },

    // A layer drawn with `visual(...; inspectable=false)` lets the pointer
    // through: Vega picks the mark beneath it for tooltips, aov:click,
    // aov:hover, touch and link groups. Vega-Lite has no mark property for
    // Vega's `interactive`, so the server styles the layer's marks
    // `aov-passive` and each compiled spec gets `interactive: false` on them
    // here (`_withLiveRows`, the cell charts). The readout leaves such a
    // layer out too (`_readoutPlan`). LOCKSTEP: `_AOV_PASSIVE`
    // (src/to_vegalite.jl) and the bare
    // `to_html(spec)` embed's `_PASSIVE_PATCH_JS` (src/to_html.jl).
    _isPassiveStyle: function(style) {
        return style === 'aov-passive' || (Array.isArray(style) && style.indexOf('aov-passive') !== -1);
    },
    _passiveMarks: function(vg) {
        var self = this;
        (function walk(marks) {
            (marks || []).forEach(function(m) {
                if (self._isPassiveStyle(m.style)) m.interactive = false;
                walk(m.marks);
            });
        })(vg && vg.marks);
        return vg;
    },

    // A stroke that paints what its fill paints reads the fill scale's domain:
    // the server ties its scale to the fill's by name, `domainRaw:
    // domain('<fill scale>')` (`_tie_paint_scales!`, src/paint_scales.jl),
    // as Vega-Lite names that scale in the spec it lowered. The runtime
    // compiles specs it rearranged since (a picker remap, rows that bring
    // ribbon groups), where Vega-Lite can name the fill's scale otherwise, and
    // Vega stops the whole view on a scale name it does not know. So each tie
    // is pointed at the scale the stroked mark's fill uses. A remap that
    // recolours the fill by another field leaves the stroke on its own field:
    // the tie is dropped, and the stroke reads its own domain as before. A
    // fill scale out of the stroke scale's reach (defined in a facet's cells
    // only) drops the tie too, and the stroke takes its fill's encoding.
    // LOCKSTEP: `_PAINT_TIE` (src/paint_scales.jl).
    _PAINT_TIE: /^domain\('([A-Za-z0-9_]*)'\)$/,
    _paintTiePatch: function(vg) {
        var tie = this._PAINT_TIE, reach = new Map(), done = new Map();
        // The rule of a channel that reads a scale: the last, after any tests.
        var scaled = function(rule) {
            var named = [].concat(rule || []).filter(function(e) { return e && typeof e.scale === 'string'; });
            return named.length ? named[named.length - 1] : null;
        };
        (function walk(group, outer) {
            var known = Object.assign({}, outer);
            (group.scales || []).forEach(function(s) { known[s.name] = s; });
            (group.scales || []).forEach(function(s) { reach.set(s, known); });
            (group.marks || []).forEach(function(m) {
                if (m.type === 'group') return walk(m, known);
                var u = m.encode && m.encode.update, f = u && scaled(u.fill), k = u && scaled(u.stroke);
                var s = f && k && known[k.scale];
                if (!s) return;
                var alike = JSON.stringify(f.field) === JSON.stringify(k.field);
                if (!done.has(s)) {
                    var raw = s.domainRaw && typeof s.domainRaw.signal === 'string' ? tie.exec(s.domainRaw.signal) : null;
                    if (!raw) return;
                    if (alike && reach.get(s)[f.scale]) {
                        if (raw[1] !== f.scale) s.domainRaw = {signal: "domain('" + f.scale + "')"};
                        done.set(s, f.scale);
                        return;
                    }
                    delete s.domainRaw;
                    done.set(s, null);
                }
                // A tie dropped, or taken by another fill's scale: a stroke on
                // its fill's field paints with the fill's encoding.
                if (alike && done.get(s) !== f.scale) u.stroke = JSON.parse(JSON.stringify(u.fill));
            });
        })(vg, {});
        return vg;
    },

    // A continuous scale whose rows all hold one value, v, is widened the
    // way `sdraw` widens it. Vega keeps the domain [v, v]: it paints every
    // mark in the colour of the middle of the scheme (all-zero counts read as
    // "many"), puts v in the middle of its axis, and labels it with six
    // decimals ('0.000000'), as a span of zero gives its tick format no step.
    // - A colour (a scale a mark's fill or stroke reads) takes
    //   AlgebraOfGraphics' `nonsingular_limits`: [0, v] or [v, 0], and [0, 1]
    //   when v is 0, so the value takes the end of the scheme that zero takes.
    // - A position (x, y and their companions), and a diverging colour whose
    //   rows all hold its `mid`, are centred on v as Makie's axis centres a
    //   singular limit: [v - |v|, v + |v|], and [-1, 1] when v is 0.
    // A wider domain needs no special labels: its ticks are formatted at
    // their step. Only a linear scale whose domain comes from the rows is
    // widened; a domain the figure states (a list, `domainMin`, `domainMax`)
    // is kept. The widening is a `domainMin`/`domainMax` signal that holds a
    // value only while the rows hold one, read from a copy of the scale that
    // keeps its natural domain (`<scale>_aov_natural`, with its `zero` and
    // `domainMid`), so `updateData` rows re-decide it. A raw domain (the
    // reader's pan/zoom, a legend zoom, a paint tie) still overrides it.
    // The y range of the hand-made explainer pictures (`extent`,
    // BayesianRegressionReports explainers/page/plot.js; snag
    // `caesium-y-range-0d1df633`, decision `06b36cb`): with `air` (a pair of
    // fractions, [0.05, 0.05] unless `config(axis=(; yautolimitmargin))`
    // sets it), a y scale (one a mark's y, y2 or yc reads) whose range
    // Vega-Lite would round out (`nice: true`, its default) instead takes
    // the rows' extent, with zero where the scale includes it, plus that
    // fraction of the span at each end that is not at zero, and is not
    // rounded out. An end at zero stays there, so bars and areas still
    // stand on the frame; Makie (`sdraw`) adds the same 5% at both ends.
    // Vega's own `padding` cannot do it: it counts pixels and moves an end
    // at zero. The extent is the copy's (`<scale>_aov_natural`), so new rows
    // re-decide it, a single value is still widened as above, and the tick
    // rule (`_tickRulePatch`) then picks its step on this range, as the
    // pictures do. An authored `nice` (true is compiled as 10 for this,
    // `_keptNice`), domain, `domainMin`/`domainMax`, a binned, log or time
    // scale and a raw Vega spec (`air` null) keep Vega's range. The
    // fractions are read from one signal, `aov_y_air`.
    // LOCKSTEP: nonsingular_limits (AlgebraOfGraphics src/algebra/layers.jl),
    // expandlimits (Makie src/makielayout/blocks/axis.jl) and the Julia
    // patch for vsave (src/singular_domain.jl). Bare pages embed the marked
    // functions directly (src/js_runtime.jl). Keep them self-contained.
    _Y_AIR_DEFAULT: [0.05, 0.05],
    /* standalone */ _singularDomainPatch: function(vg, air) {
        var airSignal = 'aov_y_air', roles = {}, ys = {}, aired = false;
        var channels = [[['x', 'x2', 'xc', 'y', 'y2', 'yc'], 'position'], [['fill', 'stroke'], 'paint']];
        (function walk(g) {
            (g.marks || []).forEach(function(m) {
                if (m.type === 'group') walk(m);
                var u = (m.encode && m.encode.update) || {};
                channels.forEach(function(r) {
                    r[0].forEach(function(p) {
                        [].concat(u[p] || []).forEach(function(e) {
                            if (e && typeof e.scale === 'string' && !roles[e.scale]) roles[e.scale] = r[1];
                            if (e && typeof e.scale === 'string' && (p === 'y' || p === 'y2' || p === 'yc')) ys[e.scale] = true;
                        });
                    });
                });
            });
        })(vg);
        (function walk(g) {
            if (Array.isArray(g.scales)) g.scales = g.scales.reduce(function(out, s) {
                var role = roles[s.name], d = s.domain;
                if (role && (s.type || 'linear') === 'linear' && d && typeof d === 'object' && !Array.isArray(d) &&
                        !('signal' in d) && s.domainMin == null && s.domainMax == null) {
                    var natural = {name: s.name + '_aov_natural', type: 'linear', domain: JSON.parse(JSON.stringify(d)), range: [0, 1]};
                    if ('zero' in s) natural.zero = s.zero;
                    if (s.domainMid != null) natural.domainMid = s.domainMid;
                    out.push(natural);
                    var D = 'domain(' + JSON.stringify(natural.name) + ')', v = D + '[0]';
                    var one = 'isFinite(' + v + ') && ' + v + ' === peek(' + D + ') ? ';
                    var centred = role === 'position' || s.domainMid != null;
                    var lo = centred ? '(' + v + ' === 0 ? -1 : ' + v + ' - abs(' + v + '))' : 'min(' + v + ', 0)';
                    var hi = centred ? '(' + v + ' === 0 ? 1 : ' + v + ' + abs(' + v + '))' : '(' + v + ' === 0 ? 1 : max(' + v + ', 0))';
                    var otherwise = {lo: 'null', hi: 'null'};
                    if (air && role === 'position' && ys[s.name] && s.nice === true && !s.bins && s.domainMid == null) {
                        var w = 'peek(' + D + ')', span = '(' + w + ' - ' + v + ')';
                        var spread = 'isFinite(' + v + ') && isFinite(' + w + ') && ' + v + ' < ' + w + ' ? ';
                        otherwise.lo = spread + '(' + v + ' === 0 ? 0 : ' + v + ' - ' + airSignal + '[0] * ' + span + ') : null';
                        otherwise.hi = spread + '(' + w + ' === 0 ? 0 : ' + w + ' + ' + airSignal + '[1] * ' + span + ') : null';
                        s.nice = false;
                        aired = true;
                    }
                    s.domainMin = {signal: one + lo + ' : ' + otherwise.lo};
                    s.domainMax = {signal: one + hi + ' : ' + otherwise.hi};
                }
                out.push(s);
                return out;
            }, []);
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
        if (aired && !(vg.signals || []).some(function(sig) { return sig.name === airSignal; }))
            (vg.signals = vg.signals || []).push({name: airSignal, value: air.slice()});
        return vg;
    } /* end standalone */,
    // The y air of a spec (see above): its `config(axis=(; yautolimitmargin))`
    // (`_aov.yAir`), or 5% at each end; none for a raw Vega spec, whose
    // scales are its author's, or a framed plot, whose frames share the
    // range their plan fixes (`_withFrame`).
    _yAir: function(spec, opts) {
        if (this._isVegaSpec(spec, opts) || this._framed(spec)) return null;
        var a = spec && spec._aov && spec._aov.yAir;
        return (Array.isArray(a) && a.length === 2 ? a : this._Y_AIR_DEFAULT).slice();
    },
    // Before the compile: an authored `nice: true` on a y scale is written
    // as 10 (the count Vega's `true` uses), so the compiled scale tells it
    // from Vega-Lite's default `nice` and keeps it (`_singularDomainPatch`).
    // LOCKSTEP: `_with_kept_nice` (src/y_range.jl).
    _keptNice: function(node) {
        if (!node || typeof node !== 'object') return node;
        var self = this, y = node.encoding && node.encoding.y, sc = y && y.scale;
        if (sc && typeof sc === 'object' && sc.nice === true) sc.nice = 10;
        ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(key) {
            if (Array.isArray(node[key])) node[key].forEach(function(sub) { self._keptNice(sub); });
        });
        self._keptNice(node.spec);
        return node;
    },

    // The x axis line at y = 0, as the hand-made explainer pictures draw it
    // (`Y(clamp(0, lo, hi))`, BayesianRegressionReports explainers/page/plot.js;
    // snag `caesium-y-range-0d1df633`, decision `06b36cb`): where a plot's
    // y range holds zero above its bottom edge, its x axis line stands at
    // zero, and its tick marks and labels stay at the bottom. Each plot (a
    // single view, a layer, a concat panel, a facet cell: a group whose
    // marks read one x scale and one continuous y scale) gets a line-only
    // copy of its bottom x axis, whose line is drawn at `scale(y, 0)` only
    // while zero is in that range, and the axis's own line shows only while
    // it is not. So a plot whose range stays above zero (or whose zero is its
    // bottom edge) draws what it drew; new rows, a resize and a zoom move or
    // hide the line in the view. A facet's axis sits under its last cell
    // (Vega-Lite's footer): each cell gets its line when the cells share
    // their y scale. An axis without a line (`domain: false`, also through
    // `config`) gives a copy without one. `config(axis=(; xaxisposition=:bottom))`
    // (`_aov.zeroLine` false) keeps the line at the bottom.
    // A group that takes its parent's size (a series in Vega-Lite's
    // `pathgroup`) is part of its parent's plot.
    // LOCKSTEP: `_zero_line_patch!` (src/y_range.jl).
    _zeroLineOn: function(spec) { return !(spec && spec._aov && spec._aov.zeroLine === false); },
    /* standalone */ _zeroLinePatch: function(vg) {
        var types = ['linear', 'pow', 'sqrt', 'symlog'], top = {}, groups = [];
        (vg.scales || []).forEach(function(s) { top[s.name] = s; });
        var inner = function(m) {
            var u = (m.encode && m.encode.update) || {};
            return ['width', 'height'].every(function(k) { return u[k] && u[k].field && u[k].field.group === k; });
        };
        (function walk(g, scales) {
            var own = Object.assign({}, scales);
            (g.scales || []).forEach(function(s) { own[s.name] = s; });
            var reads = {x: {}, y: {}};
            (function read(h) {
                (h.marks || []).forEach(function(m) {
                    if (m.type === 'group') { if (inner(m)) read(m); return; }
                    var u = (m.encode && m.encode.update) || {};
                    [['x', 'x2', 'xc'], ['y', 'y2', 'yc']].forEach(function(ps, i) {
                        ps.forEach(function(p) {
                            [].concat(u[p] || []).forEach(function(e) {
                                if (e && typeof e.scale === 'string') reads[i ? 'y' : 'x'][e.scale] = true;
                            });
                        });
                    });
                });
            })(g);
            groups.push({group: g, scales: own, x: Object.keys(reads.x), y: Object.keys(reads.y)});
            (g.marks || []).forEach(function(m) { if (m.type === 'group' && !inner(m)) walk(m, own); });
        })(vg, {});
        var main = function(a, X) { return a.scale === X && a.orient === 'bottom' && a.grid !== true; };
        var footers = [];
        groups.forEach(function(p) { (p.group.axes || []).forEach(function(a) { if (a.orient === 'bottom' && a.grid !== true) footers.push(a); }); });
        var hidden = [];
        groups.forEach(function(p) {
            if (p.x.length !== 1 || p.y.length !== 1) return;
            var X = p.x[0], Y = p.y[0], ys = p.scales[Y];
            if (!ys || types.indexOf(ys.type || 'linear') === -1) return;
            var axes = (p.group.axes || []).filter(function(a) { return main(a, X); });
            if (!axes.length && top[Y] === ys) axes = footers.filter(function(a) { return a.scale === X; });
            if (axes.length !== 1 || axes[0].domain === false) return;
            var a = axes[0], N = JSON.stringify(Y), R = 'range(' + N + ')', y0 = 'scale(' + N + ', 0)';
            var hi = 'max(' + R + '[0], peek(' + R + '))', lo = 'min(' + R + '[0], peek(' + R + '))';
            var at = 'isFinite(' + y0 + ') && ' + y0 + ' >= ' + lo + ' && ' + y0 + ' < ' + hi;
            var line = {scale: X, orient: 'bottom', grid: false, labels: false, ticks: false, aria: false,
                maxExtent: 0, minExtent: 0, offset: 0,
                encode: {domain: {update: {y: {signal: at + ' ? ' + y0 + ' - ' + hi + ' : 0'}, opacity: {signal: at + ' ? 1 : 0'}}}}};
            Object.keys(a).forEach(function(k) { if (/^domain/.test(k) || k === 'translate' || k === 'style' || k === 'zindex') line[k] = a[k]; });
            (p.group.axes = p.group.axes || []).push(line);
            if (hidden.indexOf(a) === -1) {
                hidden.push(a);
                var enc = a.encode = Object.assign({}, a.encode), dom = enc.domain = Object.assign({}, enc.domain);
                dom.update = Object.assign({}, dom.update, {opacity: {signal: at + ' ? 0 : 1'}});
            }
        });
        return vg;
    } /* end standalone */,

    // AoV's automatic pan/zoom (the `grid` selection bound to the scales,
    // `add_auto_interactivity!`) makes Vega-Lite clip every mark of its view
    // to the frame. A plot then drew less than its `vsave` file before anyone
    // zoomed: text outside the frame (labels above a schedule's lines, a
    // direct label past the right edge) was cut, and `autosize: pad` reserved
    // no room for it, so an authored `padding` stayed blank. Such a mark is
    // drawn whole until the reader zooms or pans, and is then cut at the frame
    // only along the axes the selection moves: an x-only zoom cuts at the left
    // and right edges and keeps what lies above and below the frame. The
    // reader has zoomed while the top-level `grid` signal holds a domain for a
    // projected field, which is exactly what the zoomed scale's domain reads
    // (`grid["<field>"]`, in layered, faceted and concatenated views alike; a
    // facet's store stays empty). A double-click reset clears it and draws
    // everything again. A panel of a composition can also zoom through its
    // own selection, `grid_p<k>` (`_name_panel_zooms!`, src/to_vegalite.jl),
    // beside or instead of the shared `grid`: a mark is cut once any selection
    // of its unit holds a domain. The size of a mark's frame is its group's (`width` at
    // the top, `child_width` in a facet cell, ...); a mark in a group whose
    // size is not a signal or a number is cut at the whole frame once zoomed.
    // A layer that authors `clip: true` keeps it: its marks carry
    // `aov-own-clip`. LOCKSTEP: `_AOV_OWN_CLIP` (src/to_vegalite.jl) and the
    // bare `to_html(spec)` embed's `_PAN_ZOOM_CLIP_JS` (src/to_html.jl).
    //
    // A map (`aov_zoom`, Julia's `_add_map_zoom!`) is cut the same way at its
    // whole frame: every mark of a group that draws its areas (the view, or
    // each facet cell: a geoshape's `shape` marks, a geobox's `rect` marks
    // with the `aov-geobox` style) is drawn whole until the reader zooms or pans, and
    // cut at the group's frame from then until the reset. Vega-Lite clips no
    // map mark of its own, so a mark already clipped was authored so (a
    // framed RegionExplorer map clips every layer) and stays cut throughout.
    // AoV's automatic zoom selections: the figure's `grid`, and a composition
    // panel's own `grid_p<k>`. LOCKSTEP: `_is_auto_zoom_name` (src/to_vegalite.jl).
    _isZoomSignal: function(name) { return /^grid(_p\d+)?$/.test(name || ''); },
    // Each zoom selection's field signals, from its object signal: `grid`
    // updates to {"<field>": grid_<field>, …}. Keyed by what a scale's
    // domainRaw reads, `grid["<field>"]`, each the field signal's name.
    _zoomFieldSignals: function(signals) {
        var self = this, refs = {};
        (signals || []).forEach(function(s) {
            if (!self._isZoomSignal(s.name) || typeof s.update !== 'string') return;
            var re = /("(?:[^"\\]|\\.)*")\s*:\s*([A-Za-z_$][\w$]*)/g, m;
            while ((m = re.exec(s.update))) refs[s.name + '[' + m[1] + ']'] = m[2];
        });
        return refs;
    },
    _panZoomClip: function(vg) {
        if (vg && (vg.signals || []).some(function(s) { return s.name === 'aov_zoom'; })) {
            var moved = this._MAP_MOVED;
            (function walk(group) {
                var marks = group.marks || [];
                var map = marks.some(function(m) {
                    return m.type === 'shape' || [].concat(m.style || []).indexOf('aov-geobox') !== -1;
                });
                marks.forEach(function(m) {
                    if (m.type === 'group') return walk(m);
                    if (!map || m.clip) return;
                    m.clip = {signal: moved};
                });
            })(vg);
        }
        var self = this;
        if (!vg || !(vg.signals || []).some(function(s) { return self._isZoomSignal(s.name); })) return vg;
        function size(v) {
            return v && typeof v.signal === 'string' ? '(' + v.signal + ')' : typeof v === 'number' ? String(v) : null;
        }
        // A unit's zoomed fields: one entry per selection and projected field.
        (function walk(group, w, h, fields) {
            var own = [];
            (group.signals || []).forEach(function(s) {
                var sel = /_tuple_fields$/.test(s.name) ? s.name.replace(/_tuple_fields$/, '') : null;
                if (!sel || !self._isZoomSignal(sel) || !Array.isArray(s.value)) return;
                s.value.forEach(function(f) { own.push({sel: sel, field: f.field, channel: f.channel}); });
            });
            if (own.length) fields = own;
            (group.marks || []).forEach(function(m) {
                if (m.type === 'group') {
                    var u = (m.encode && m.encode.update) || {};
                    walk(m, size(u.width), size(u.height), fields);
                    return;
                }
                if (m.clip !== true || !fields || !fields.length) return;
                if ([].concat(m.style || []).indexOf('aov-own-clip') !== -1) return;
                var channels = fields.map(function(f) { return f.channel; });
                var x = channels.indexOf('x') !== -1, y = channels.indexOf('y') !== -1;
                var zoomed = fields.map(function(f) { return 'isValid(' + f.sel + '[' + JSON.stringify(f.field) + '])'; }).join(' || ');
                var cut = x && !y && w ? "pathShape('M0,-100000H' + " + w + " + 'V100000H0Z')" :
                    y && !x && h ? "pathShape('M-100000,0H100000V' + " + h + " + 'H-100000Z')" : 'true';
                m.clip = {signal: '(' + zoomed + ') ? ' + cut + ' : false'};
            });
        })(vg, 'width', 'height', null);
        return vg;
    },

    // --- Each facet cell zooms its own unlinked axes ---
    // Vega-Lite computes AoV's automatic pan/zoom (`grid`, or a composition
    // panel's `grid_p<k>`) inside each facet cell, from that cell's own
    // scale, then pushes it to one top-level signal per field
    // (`grid_<field>`, `push: "outer"`) that every cell's scale reads back
    // (`domainRaw: grid["<field>"]`). On an axis the figure unlinks
    // (`linkxaxes`/`linkyaxes=:none`: the scale is defined in the cell), a
    // zoom in one cell therefore set every cell to that interval, far from most
    // cells' data. A scale defined in a cell now reads the cell's own
    // `grid_<field>`, which is no longer pushed, so each cell zooms alone; an
    // axis the cells share (a scale outside the cell) keeps the pushed
    // signal and zooms in every cell. A double-click still resets every cell
    // (each cell signal's own `view` dblclick handler). The top-level `grid`
    // stays empty while only cells zoom, so the runtime follows the cells
    // through two top-level signals: `aov_cell_zoom` changes with every cell
    // zoom (_refLabelsWatch), and a change of `aov_cell_zoom_reset` clears
    // every cell's zoom (_legendZoomApply). A cell's `on` handler is not
    // run when a top-level signal it names changes (measured: a cell can
    // push to one, but not hear one), so each cell copies the reset into its
    // own `aov_cell_zoom_reset_cell` through an `update`, which does follow
    // it, and its zoom signals listen to that copy. The frame clip (_panZoomClip,
    // which runs first) reads `grid["<field>"]`; in such a cell it now reads
    // the cell's signal. LOCKSTEP: `_FACET_CELL_ZOOM_JS` (src/to_html.jl).
    _CELL_ZOOM: 'aov_cell_zoom',
    _CELL_ZOOM_RESET: 'aov_cell_zoom_reset',
    _facetCellZoom: function(vg) {
        var self = this, TICK = self._CELL_ZOOM, RESET = self._CELL_ZOOM_RESET, any = false;
        var refs = self._zoomFieldSignals(vg && vg.signals);
        if (!Object.keys(refs).length) return vg;
        (function walk(group) {
            (group.marks || []).forEach(function(m) {
                if (m.type !== 'group') return;
                if (m.from && m.from.facet) {
                    var own = {}, names = [];
                    (m.scales || []).forEach(function(s) {
                        var ref = s.domainRaw && typeof s.domainRaw.signal === 'string' ? s.domainRaw.signal : null;
                        var name = ref && refs[ref];
                        if (!name || !(m.signals || []).some(function(x) { return x.name === name && x.push === 'outer'; })) return;
                        own[ref] = name;
                        if (names.indexOf(name) === -1) names.push(name);
                        s.domainRaw = {signal: name};
                    });
                    if (names.length) {
                        any = true;
                        m.signals.forEach(function(x) {
                            if (names.indexOf(x.name) === -1) return;
                            delete x.push;
                            x.on = (x.on || []).concat([{events: {signal: RESET + '_cell'}, update: 'null'}]);
                        });
                        m.signals.push({name: RESET + '_cell', update: RESET});
                        m.signals.push({name: TICK, push: 'outer', on: [{
                            events: names.map(function(n) { return {signal: n}; }), update: TICK + ' + 1'}]});
                        (function clip(g) {
                            (g.marks || []).forEach(function(mk) {
                                if (mk.clip && typeof mk.clip.signal === 'string') {
                                    Object.keys(own).forEach(function(ref) { mk.clip.signal = mk.clip.signal.split(ref).join(own[ref]); });
                                }
                                if (mk.type === 'group') clip(mk);
                            });
                        })(m);
                    }
                }
                walk(m);
            });
        })(vg);
        if (any) vg.signals.push({name: TICK, value: 0}, {name: RESET, value: 0});
        return vg;
    },

    // --- Clearing a legend selection: a click on blank plot space ---
    // Vega-Lite follows every click in the view with its legend selection's
    // "clear" handler, `!event.item || !datum ? null : <last entry>`, forced.
    // Blank space it recognises only where no item is picked, so a click on
    // a facet cell (a group whose datum is the cell's facet values), on a
    // tooltip scatter's nearest-point overlay (its datum is the nearest
    // point), on a data mark or at the end of a pan set the selection to the
    // last clicked entry again: the click cleared nothing, and a selection
    // of several entries shrank to that one (with Shift, that entry was
    // dropped). On each legend selection AoV adds, the patch fires that
    // handler only when `aovLegendClear(event)` holds (_legendClears): a
    // click without Shift whose press did not move more than _CLICK_SLOP px
    // (`aov_legend_press`; `aov:click` tells a drag the same way,
    // _attachClick) and which lands on blank space: no item, a group's
    // background (the view, a facet cell, a concat panel), or the
    // nearest-point overlay away from the point's own shape. It then clears
    // the selection; any other click leaves the selection as it is. The test
    // is a function because a stream filter does not see a signal's current
    // value (the press of this click), while `view.signal` does.
    _LEGEND_PRESS: 'aov_legend_press',
    _legendClearOn: function(spec) {
        return !!(spec && spec._aov && spec._aov.legendInteraction);
    },
    _legendClears: function(event) {
        if (!event || event.shiftKey) return false;
        var view = event.vega && event.vega.view && event.vega.view(), press = null;
        try { press = view ? view.signal(this._LEGEND_PRESS) : null; } catch (err) { /* not patched */ }
        if (press && (Math.abs(event.clientX - press[0]) > this._CLICK_SLOP ||
            Math.abs(event.clientY - press[1]) > this._CLICK_SLOP)) return false;
        var item = event.item;
        if (!item || !item.mark || item.mark.marktype === 'group') return true;
        return item.isVoronoi ? !this._overlayPoint(event) : !item.datum;
    },
    // A nearest-point overlay covers the plot. Only count a hit inside
    // the point's own bounds, in the coordinates of its group.
    _overlayPoint: function(event) {
        var point = event.item.datum, group = point && point.mark && point.mark.group;
        if (!point || !point.bounds || !group || !event.vega || !event.vega.xy) return null;
        var xy = event.vega.xy(group);
        return point.bounds.contains(xy[0], xy[1]) ? point : null;
    },
    _registerLegendClear: function() {
        if (this._legendClearRegistered || typeof vega === 'undefined' || !vega.expressionFunction) return;
        var self = this;
        vega.expressionFunction('aovLegendClear', function(event) { return self._legendClears(event); });
        this._legendClearRegistered = true;
    },
    _legendClearPatch: function(vg, spec) {
        var self = this;
        var names = self._legendGroups(self._legendUnits(spec)).map(function(l) { return l.name + '_'; });
        if (!names.length || !vg) return vg;
        var clear = /^!event\.item \|\| !datum \? null : /, found = false;
        (vg.signals || []).forEach(function(s) {
            if (!names.some(function(n) { return s.name.indexOf(n) === 0; })) return;
            (s.on || []).forEach(function(h) {
                if (typeof h.update !== 'string' || !clear.test(h.update)) return;
                // Vega-Lite shares these stream objects with the selection's
                // toggle signal, which must still see every click: copy them.
                var events = h.events && h.events.merge ? h.events.merge : [].concat(h.events || []);
                h.events = events.map(function(e) {
                    return Object.assign({}, e, {filter: [].concat(e.filter || [], ['aovLegendClear(event)'])});
                });
                h.update = 'null';
                h.force = true;
                found = true;
            });
        });
        if (!found) return vg;
        self._registerLegendClear();
        vg.signals.push({name:self._LEGEND_PRESS, value:null,
            on:[{events:{source:'view', type:'pointerdown'}, update:'[event.clientX, event.clientY]'}]});
        return vg;
    },

    // --- Legend zoom: config(legend_zoom=true) (src/link.jl) ---
    // Selecting colour legend entries zooms each panel's continuous x and y
    // axes to the marks of the selected entries; clearing the selection
    // brings back the full view. Only marks coloured by a legend's field
    // count, so an uncoloured identity line, a reference rule or band never
    // holds the range: it is cut at the frame, as during a zoom.
    // - The compile patch (_legendZoomPatch) adds the top-level signal
    //   `aov_legend_zoom`, an object of domains keyed by scale and panel, or
    //   null. Every continuous position scale with a data-driven domain
    //   falls back to it after the reader's pan/zoom (`grid`), so a wheel
    //   zoom still starts from the zoomed view. A scale defined in a facet
    //   cell is keyed by the cell's facet values (`parent[...]` in its
    //   `domainRaw`), so each panel of independent scales zooms to its own
    //   marks, and a shared scale takes the extent over every panel. A
    //   panel with no selected marks keeps its full range. An authored
    //   domain (a literal list) is kept.
    // - A listener on each legend selection (_legendZoomWatch) computes the
    //   domains from the scenegraph (_legendZoomExtents), with a 5 % margin,
    //   and clears the reader's pan/zoom so the new zoom shows. A data
    //   change re-fits an active zoom to the new rows (_dataChanged).
    // - A click on blank plot space clears the selection, and with it the
    //   zoom; a pan keeps it (_legendClearPatch, on every legend selection).
    _LEGEND_ZOOM: 'aov_legend_zoom',
    _LEGEND_ZOOM_SCALES: ['linear', 'log', 'pow', 'sqrt', 'symlog', 'time', 'utc'],
    _legendZoomOn: function(spec) {
        return !!(spec && spec._aov && spec._aov.legendZoom === true && spec._aov.legendInteraction);
    },
    // What the zoom reads from a compiled Vega spec: the zoomable scales by
    // name (type, the facet fields of the group defining them), the groups
    // that define them, every data mark that positions on one of them (its
    // position channels and the fields its fill/stroke colour by), and the
    // reader's pan/zoom signals (the top-level `grid` signal's fields).
    _legendZoomPlan: function(vg) {
        var self = this, defs = {}, groups = {}, marks = {}, used = {};
        var POS = ['x', 'x2', 'xc', 'y', 'y2', 'yc'];
        function facetOf(m) {
            var f = m.from && m.from.facet;
            var by = f && f.groupby ? [].concat(f.groupby) : [];
            return by.length && by.every(function(g) { return typeof g === 'string'; }) ? by : null;
        }
        (function walk(g, gname, facet) {
            (g.scales || []).forEach(function(s) {
                if (self._LEGEND_ZOOM_SCALES.indexOf(s.type || 'linear') === -1 || self._statedDomain(s.domain)) return;
                if (s.domainRaw && typeof s.domainRaw.signal !== 'string') return;
                defs[s.name] = {type:s.type || 'linear', group:gname, facet:facet};
            });
            (g.marks || []).forEach(function(m) {
                if (m.type === 'group') return walk(m, m.name, facetOf(m));
                var u = (m.encode && m.encode.update) || {}, chans = [], colors = [];
                POS.forEach(function(p) {
                    [].concat(u[p] || []).forEach(function(e) {
                        if (!e || e.test || typeof e.scale !== 'string') return;
                        if (typeof e.field === 'string') chans.push({scale:e.scale, get:vega.field(e.field)});
                        else if (typeof e.value === 'number') chans.push({scale:e.scale, value:e.value});
                    });
                });
                ['fill', 'stroke'].forEach(function(p) {
                    [].concat(u[p] || []).forEach(function(e) {
                        if (e && typeof e.field === 'string' && colors.indexOf(e.field) === -1) colors.push(e.field);
                    });
                });
                if (!m.name || !chans.length) return;
                chans.forEach(function(c) { used[c.scale] = true; });
                marks[m.name] = {chans:chans, colors:colors};
            });
        })(vg, null, null);
        var scales = {};
        Object.keys(defs).forEach(function(n) {
            if (!used[n]) return;
            scales[n] = defs[n];
            if (defs[n].group) (groups[defs[n].group] = groups[defs[n].group] || []).push(n);
        });
        Object.keys(marks).forEach(function(n) {
            marks[n].chans = marks[n].chans.filter(function(c) { return scales[c.scale]; });
            if (!marks[n].chans.length) delete marks[n];
        });
        // The reader's pan/zoom: one signal per zoomed field, the ones
        // `grid_tuple` follows (`grid_x || grid_y`), at the top level in a
        // single view and pushed there from a facet's cells; a composition
        // panel's own selection `grid_p<k>` likewise (`grid_p<k>_tuple`).
        var grid = [];
        (function walk(g) {
            (g.signals || []).forEach(function(s) {
                if (!/_tuple$/.test(s.name) || !self._isZoomSignal(s.name.replace(/_tuple$/, ''))) return;
                (s.on || []).forEach(function(h) {
                    [].concat(h.events || []).forEach(function(e) {
                        if (!e || typeof e.signal !== 'string') return;
                        (e.signal.match(/\bgrid_[A-Za-z_$][\w$]*/g) || []).forEach(function(n) {
                            if (grid.indexOf(n) === -1) grid.push(n);
                        });
                    });
                });
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m); });
        })(vg);
        return {scales:scales, groups:groups, marks:marks, grid:grid};
    },
    // A panel's key for scale `name`: its name, then each facet value of
    // the cell that defines it. LOCKSTEP: _legendZoomKeyExpr.
    _legendZoomKey: function(name, facet, datum) {
        var key = name, self = this;
        (facet || []).forEach(function(f) { key += '|' + (datum ? datum[self._fieldName(f)] : undefined); });
        return key;
    },
    _legendZoomKeyExpr: function(name, facet) {
        var self = this;
        return [JSON.stringify(name)].concat((facet || []).map(function(f) {
            return '"|" + parent[' + JSON.stringify(self._fieldName(f)) + ']';
        })).join(' + ');
    },
    _legendZoomPatch: function(vg) {
        var self = this, plan = self._legendZoomPlan(vg), Z = self._LEGEND_ZOOM;
        if (!Object.keys(plan.scales).length) return vg;
        vg.signals = (vg.signals || []).concat([{name:Z, value:null}]);
        (function walk(g) {
            (g.scales || []).forEach(function(s) {
                var d = plan.scales[s.name];
                if (!d) return;
                var zoom = Z + ' ? ' + Z + '[' + self._legendZoomKeyExpr(s.name, d.facet) + '] : null';
                s.domainRaw = {signal: s.domainRaw ? '(' + s.domainRaw.signal + ') || (' + zoom + ')' : zoom};
            });
            (g.marks || []).forEach(function(m) {
                if (m.type === 'group') return walk(m);
                // Cut at the frame while zoomed, as a pan/zoom cuts
                // (_panZoomClip); an authored clip stays.
                if (!plan.marks[m.name] || m.clip === true) return;
                var own = m.clip && typeof m.clip.signal === 'string' ? '(' + m.clip.signal + ')' : 'false';
                m.clip = {signal: Z + ' ? true : ' + own};
            });
        })(vg);
        return vg;
    },
    // The selected values of each colour field, from the legends' selection
    // stores: {field: [values]}, an empty list for a legend with nothing
    // selected; null when no legend has a selection.
    _legendZoomSelection: function(view, legends) {
        var out = {}, any = false;
        legends.forEach(function(legend) {
            var values = [];
            try {
                (view.data(legend.name + '_store') || []).forEach(function(t) {
                    if (t && t.values && t.values.length) values.push(t.values[0]);
                });
            } catch (err) { return; }
            if (values.length) any = true;
            legend.fields.forEach(function(f) { if (!(f in out)) out[f] = values; });
        });
        return any ? out : null;
    },
    // Each zoomed scale's domain over the selected marks, by panel key:
    // {key: [lo, hi]}, or null when no selected mark is drawn.
    _legendZoomExtents: function(view, plan, sel) {
        var self = this, ext = {}, roots = {};
        Object.keys(plan.scales).forEach(function(n) { if (!plan.scales[n].group) roots[n] = n; });
        (function walk(mark, keys) {
            if (/^(axis|legend|title)/.test(mark.role || '')) return;
            if (mark.marktype === 'group') {
                var own = plan.groups[mark.name];
                (mark.items || []).forEach(function(item) {
                    var k = keys;
                    if (own) {
                        k = Object.assign({}, keys);
                        own.forEach(function(n) { k[n] = self._legendZoomKey(n, plan.scales[n].facet, item.datum); });
                    }
                    (item.items || []).forEach(function(m) { walk(m, k); });
                });
                return;
            }
            var mp = plan.marks[mark.name];
            if (!mp) return;
            var field = null;
            mp.colors.forEach(function(f) { if (field === null && sel[f]) field = f; });
            if (field === null) return;
            var chosen = sel[field], getColor = vega.field(field);
            (mark.items || []).forEach(function(item) {
                var d = item.datum;
                if (!d || (chosen.length && chosen.indexOf(getColor(d)) === -1)) return;
                mp.chans.forEach(function(c) {
                    var key = keys[c.scale];
                    if (key === undefined) return;
                    var v = c.get ? c.get(d) : c.value;
                    v = v instanceof Date ? +v : v;
                    if (typeof v !== 'number' || !isFinite(v)) return;
                    if (plan.scales[c.scale].type === 'log' && !(v > 0)) return;
                    var e = ext[key] = ext[key] || {scale:c.scale, lo:v, hi:v};
                    if (v < e.lo) e.lo = v;
                    if (v > e.hi) e.hi = v;
                });
            });
        })(view.scenegraph().root, roots);
        var keys = Object.keys(ext);
        if (!keys.length) return null;
        var out = {};
        keys.forEach(function(key) {
            var e = ext[key], type = plan.scales[e.scale].type;
            out[key] = self._legendZoomMargin(type, e.lo, e.hi);
        });
        return out;
    },
    // A domain around [lo, hi] with 5 % of its span on each side, so marks
    // at the edge are drawn whole: in decades on a log scale; a single value
    // gets ±5 % of itself (±1 at zero, ±12 hours on a time scale).
    _legendZoomMargin: function(type, lo, hi) {
        if (type === 'log') {
            var a = Math.log(lo), b = Math.log(hi), m = b > a ? (b - a) * 0.05 : Math.log(1.05);
            return [Math.exp(a - m), Math.exp(b + m)];
        }
        var span = hi - lo;
        var pad = span > 0 ? span * 0.05 : (type === 'time' || type === 'utc') ? 43200000 : (Math.abs(lo) * 0.05 || 1);
        return [lo - pad, hi + pad];
    },
    // Called once per settled embed: follow each legend selection. The
    // listener is the view's own, so it goes with the view (§R3).
    _legendZoomWatch: function(id, view, spec, vg) {
        var self = this;
        delete self._legendZooms[id];
        if (!self._legendZoomOn(spec) || !vg) return;
        var plan = self._legendZoomPlan(vg);
        var legends = self._legendGroups(self._legendUnits(spec));
        if (!legends.length || !Object.keys(plan.scales).length) return;
        try { view.signal(self._LEGEND_ZOOM); } catch (err) { return; }
        self._legendZooms[id] = {plan:plan, legends:legends, selected:JSON.stringify(null)};
        legends.forEach(function(legend) {
            try {
                view.addSignalListener(legend.name, function() {
                    Promise.resolve().then(function() {
                        if (self.views[id] === view) self._legendZoomApply(id, true);
                    });
                });
            } catch (err) { /* no such selection: nothing to follow */ }
        });
    },
    // Re-fit the zoom to the current selection. `reset` (a selection
    // change) also clears the reader's pan/zoom, so a new selection shows
    // whole. A selection set again to the same entries changes nothing here.
    _legendZoomApply: function(id, reset) {
        var self = this, view = self.views[id], st = self._legendZooms[id];
        if (!view || !st) return Promise.resolve();
        var sel = self._legendZoomSelection(view, st.legends), was = st.selected;
        st.selected = JSON.stringify(sel);
        if (reset && st.selected === was) return Promise.resolve();
        var value = sel ? self._legendZoomExtents(view, st.plan, sel) : null;
        if (!reset && value === null && view.signal(self._LEGEND_ZOOM) === null) return Promise.resolve();
        if (reset) {
            st.plan.grid.forEach(function(n) { try { view.signal(n, null); } catch (err) { /* not settable */ } });
            // Facet cells that zoom their own axes (_facetCellZoom).
            try { view.signal(self._CELL_ZOOM_RESET, view.signal(self._CELL_ZOOM_RESET) + 1); } catch (err) { /* no such cells */ }
        }
        view.signal(self._LEGEND_ZOOM, value);
        return view.runAsync();
    },

    // The raw rows of datasets changed via updateData/appendData are kept per plot, and
    // re-embeds (resize, remapEncoding) compile the spec with them in place of its own.
    // An `image` (_lightImageURL) is a second view beside the plot's own:
    // it takes copies of those rows, because Vega writes its own fields
    // onto the rows it draws, and records none of the spec's rows.
    _withLiveRows: function(id, opts, gen, spec, image) {
        var self = this, patch = opts.patch;
        return Object.assign({}, opts, {patch: function(vg) {
            if (typeof patch === 'function') vg = patch(vg);
            if (!image) self._keepFitSources(vg, spec);
            self._passiveMarks(vg);
            self._paintTiePatch(vg);
            self._singularDomainPatch(vg, self._yAir(spec, opts));
            if (!self._isVegaSpec(spec, opts)) {
                self._tickRulePatch(vg);
                if (self._zeroLineOn(spec)) self._zeroLinePatch(vg);
            }
            self._panZoomClip(vg);
            self._mapWheelPatch(vg);
            self._facetCellZoom(vg);
            if (self._legendClearOn(spec)) self._legendClearPatch(vg, spec);
            if (self._legendZoomOn(spec)) self._legendZoomPatch(vg);
            // Capture the embed-time swap plan BEFORE `_bindTicks`/`_bindDomains`
            // rewrite literal axes/domains and BEFORE `_liveRows` overrides values.
            var swapPlan = (!image && self._gens[id] === gen && !self._isVegaSpec(spec, opts)) ?
                self._buildSwapPlan(id, (self._cur[id] || {}).spec, vg) : null;
            self._bindTicks(vg);
            // A framed plot's domains are the frame plan's (_withFrame).
            if (!self._framed(spec)) self._bindDomains(vg);
            // An embed superseded or disposed while compiling still compiles;
            // it must not re-create the plot's state. An image is drawn
            // whole whatever embed runs meanwhile.
            if (!image && self._gens[id] !== gen) return vg;
            if (!image) {
                if (swapPlan) self._swapPlans[id] = swapPlan;
                else delete self._swapPlans[id];
            }
            if (!self._isVegaSpec(spec, opts)) self._gradientLabelsPatch(vg);
            self._legendColumnsPatch(id, vg);
            self._labelsUprightPatch(id, vg);
            self._labelsLevelPatch(id, vg);
            self._labelBreaksPatch(id, vg);
            self._legendFramePatch(id, vg);
            self._titleBreaksPatch(id, vg);
            self._legendTitleBreaksPatch(id, vg);
            var zoom = self._mapZooms[id];
            if (zoom) (vg.signals || []).forEach(function(s) { if (s.name === self._AOV_ZOOM) s.value = zoom; });
            var live = self._liveRows[id] || {}, specRows = image ? {} : (self._specRows[id] = {});
            (vg.data || []).forEach(function(d) {
                var needCopy = !!(image || (d.transform && d.transform.length) || (d.format && d.format.parse));
                if (Array.isArray(d.values)) {
                    specRows[d.name] = d.values;
                    d.values = needCopy ? self._copyRows(d.values) : self._freshRows(d.values);
                }
                var rows = live[d.name];
                if (rows) d.values = needCopy ? self._copyRows(rows) : self._freshRows(rows);
            });
            if (!image) self._dropEmptyLegends(id, vg);
            else {
                var empty = self._emptyLegends(vg);
                vg.legends = (vg.legends || []).filter(function(L) { return empty.indexOf(L) === -1; });
            }
            if (!self._isVegaSpec(spec, opts)) self._tooltipNumbersPatch(vg, self._compactWords(spec));
            // Last, so it reads the texts every patch above left.
            if (!image) self._keepTextsPatch(id, vg);
            return vg;
        }});
    },

    // --- Map pan and zoom (Julia's `_add_map_zoom!`) ---
    // A map's spec carries its mouse gestures (wheel, drag) as handlers of
    // its `aov_zoom` signal, so they work in any Vega embed. The runtime adds
    // what a spec cannot hold:
    // - touch: two fingers pinch-zoom around their midpoint and move the map
    //   with them (_mapPinchStart/_mapPinchMove), and one finger still
    //   scrolls the page. Vega cannot do this from the spec: it cancels every
    //   view event it listens to except the wheel (its default `events`
    //   config), so a touch handler there would stop one-finger scrolls and
    //   taps, and it cancels only once a running redraw has finished, too
    //   late to hold off the page's own pinch zoom. The runtime cancels a
    //   two-finger move at once, and nothing else;
    // - a wheel turn that zooms the map never scrolls the page, also while a
    //   heavy map is still redrawing the previous step (Vega's own cancel
    //   waits for that redraw), and a turn the map cannot follow (out at the
    //   fitted view, in at the closest zoom, a sideways swipe) is the page's,
    //   so a page whose map stays in view still scrolls over it. Vega's
    //   cancel (the spec's `consume`) cannot tell the two apart: it is
    //   unconditional and an event filter cannot read a signal, so the
    //   runtime drops it (_mapWheelPatch) and decides alone (_mapWheelTaken);
    // - a reset control, shown while the map is zoomed or moved, that brings
    //   back the fitted view. Not a double-click: on a map every pixel is a
    //   region, so a double-click is also two `aov:click`s, which a
    //   click-to-drill map acts on;
    // - the zoom carried into every re-embed of the same element (container
    //   resize, fit correction, theme, update_spec, a picker or legend
    //   restore), set as the compiled signal's starting value (_withLiveRows)
    //   so the map is never drawn at the fitted view in between. A new
    //   element (an htmx swap) starts at the fitted view;
    // - marks cut at the frame once zoomed (_panZoomClip).
    // LOCKSTEP: `_AOV_ZOOM` and `_MAP_ZOOM_MAX` in src/to_vegalite.jl.
    _AOV_ZOOM: 'aov_zoom',
    _MAP_ZOOM_MAX: 1000,
    _mapZoom: function(id, view, vg) {
        var self = this, name = self._AOV_ZOOM;
        var has = vg && (vg.signals || []).some(function(s) { return s.name === name; });
        if (!has) { delete self._mapZooms[id]; return; }
        var o = view.origin(), pad = view.padding();
        self._zoomResetControl(id, self._els[id], o[0] + pad.left, o[1] + pad.top);
        self._mapZoomElement(id, self._els[id]);
        // Held by the view, so it may close over it; it reaches the control
        // by id.
        view.addSignalListener(name, function(n, value) { self._mapZoomChanged(id, value); });
        self._mapZoomChanged(id, view.signal(name));
    },
    // The live view of a plot that zooms as a map, else null.
    _mapView: function(id) {
        var view = this.views[id];
        if (!view) return null;
        try { view.signal(this._AOV_ZOOM); } catch (err) { return null; }
        return view;
    },
    // The element's own listeners, attached once per element and kept across
    // re-embeds; they reach the plot by id and hold no view (R3).
    _mapZoomElement: function(id, el) {
        var self = this;
        if (!el || el._aovMapZoom) return;
        el._aovMapZoom = true;
        var mine = function() { return self._els[id] === el; };
        el.addEventListener('touchstart', function(event) { if (mine()) self._mapPinchStart(id, event); }, {passive: true});
        el.addEventListener('touchmove', function(event) { if (mine()) self._mapPinchMove(id, event); }, {passive: false});
        var end = function(event) { if (mine()) self._mapPinchStart(id, event); };
        el.addEventListener('touchend', end, {passive: true});
        el.addEventListener('touchcancel', end, {passive: true});
        // In the capture phase, so the zoom is read before Vega's listener on
        // the drawing applies the turn: the turn back to the fitted view
        // still zooms, and is cancelled.
        el.addEventListener('wheel', function(event) {
            var t = event.target, view;
            if (!mine() || !t || !t.closest || !t.closest('canvas.marks, svg.marks')) return;
            view = self._mapView(id);
            if (view && self._mapWheelTaken(view.signal(self._AOV_ZOOM), event)) event.preventDefault();
        }, {capture: true, passive: false});
    },
    // Whether the map takes a wheel turn from the page: whether the turn
    // changes the zoom `z`, by the rule of the spec's wheel handler (Julia's
    // `_map_zoom_params`). A trackpad pinch arrives as a wheel with ctrlKey;
    // it stays the map's where the map cannot zoom further, as a two-finger
    // touch does (_mapPinchMove), so the page never zooms under a map. A
    // change below 1e-9 of the zoom is rounding, not a change a reader sees:
    // one notch in and one out leave k at 1.0000000000000002.
    // LOCKSTEP: `_MAP_WHEEL_JS` (src/to_html.jl).
    _mapWheelTaken: function(z, event) {
        if (event.ctrlKey || !z) return true;
        var k = Math.min(Math.max(z.k * Math.pow(1.001, -event.deltaY * Math.pow(16, event.deltaMode)), 1),
            this._MAP_ZOOM_MAX);
        return Math.abs(k - z.k) > 1e-9 * z.k;
    },
    // The compiled map spec without Vega's cancel of the wheel (see
    // _mapZoom's notes); the handler still zooms. LOCKSTEP:
    // `_MAP_WHEEL_PATCH_JS` (src/to_html.jl).
    _mapWheelPatch: function(vg) {
        var name = this._AOV_ZOOM;
        ((vg && vg.signals) || []).forEach(function(s) {
            if (s.name !== name) return;
            (s.on || []).forEach(function(h) {
                [].concat(h.events || []).forEach(function(e) { if (e && e.type === 'wheel') delete e.consume; });
            });
        });
        return vg;
    },
    // A point given in client coordinates, in the coordinates of the facet
    // cell it lies in (the view's own when it is not faceted), with that
    // cell's offset: the frame Vega's `x(group())` reads for the wheel.
    _mapPoint: function(id, view, cx, cy) {
        var el = this._els[id], drawing = el && el.querySelector('canvas.marks, svg.marks');
        if (!drawing) return null;
        var r = drawing.getBoundingClientRect(), o = view.origin(), pad = view.padding();
        var x = cx - r.left - (drawing.clientLeft || 0) - o[0] - pad.left;
        var y = cy - r.top - (drawing.clientTop || 0) - o[1] - pad.top;
        var ox = 0, oy = 0, scene = view.scenegraph().root, top = scene && scene.items && scene.items[0];
        ((top && top.items) || []).forEach(function(mark) {
            if (mark.marktype !== 'group' || mark.name !== 'cell') return;
            (mark.items || []).forEach(function(c) {
                if (x >= c.x && x <= c.x + c.width && y >= c.y && y <= c.y + c.height) { ox = c.x; oy = c.y; }
            });
        });
        return {x: x - ox, y: y - oy, ox: ox, oy: oy};
    },
    _touchSpan: function(event) {
        var a = event.touches[0], b = event.touches[1];
        return {d: Math.max(Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), 1),
            x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2};
    },
    // Two fingers down start a pinch from the map's zoom at that moment; any
    // other count of fingers ends it (one finger is the page's, or a tap).
    _mapPinchStart: function(id, event) {
        delete this._mapPinches[id];
        var view = this._mapView(id);
        if (!view || !event.touches || event.touches.length !== 2) return;
        var span = this._touchSpan(event), m = this._mapPoint(id, view, span.x, span.y);
        var z = view.signal(this._AOV_ZOOM);
        if (m && z) this._mapPinches[id] = {d: span.d, x: m.x, y: m.y, ox: m.ox, oy: m.oy, z: {k: z.k, x: z.x, y: z.y}};
    },
    // The point under the first midpoint stays under the current one, and
    // the zoom follows the fingers' spread.
    _mapPinchMove: function(id, event) {
        var p = this._mapPinches[id], view = p && this._mapView(id);
        if (!view || !event.touches || event.touches.length !== 2) return;
        if (event.cancelable) event.preventDefault();
        var span = this._touchSpan(event), m = this._mapPoint(id, view, span.x, span.y);
        if (!m) return;
        var mx = m.x + m.ox - p.ox, my = m.y + m.oy - p.oy;
        var k = Math.min(Math.max(p.z.k * span.d / p.d, 1), this._MAP_ZOOM_MAX);
        view.signal(this._AOV_ZOOM, {k: k, x: mx - k / p.z.k * (p.x - p.z.x), y: my - k / p.z.k * (p.y - p.z.y)});
        view.runAsync();
    },
    // Whether the zoom `z` shows the fitted view, {k: 1, x: 0, y: 0}, up to
    // rounding. Zooming back to the fitted view seldom lands on it exactly:
    // one wheel notch in and one out leave k = 1.0000000000000002 and x, y
    // some 1e-14 px off 0, and a pinch back leaves the like. So k within 1e-9
    // of 1 (where _mapWheelTaken leaves a turn down to the page) and x, y
    // within 1e-6 px of 0 are at rest: the reset control hides, no zoom is
    // kept for a re-embed, and marks are drawn whole (_MAP_MOVED, the same
    // test as a Vega expression, for _panZoomClip). LOCKSTEP:
    // `_MAP_ZOOM_MOVED` (src/to_vegalite.jl), which the bare `to_html(spec)`
    // embed's `_PAN_ZOOM_CLIP_JS` uses.
    _MAP_MOVED: 'abs(aov_zoom.k - 1) > 1e-9 || abs(aov_zoom.x) > 1e-6 || abs(aov_zoom.y) > 1e-6',
    _mapZoomAtRest: function(z) {
        return !z || (Math.abs(z.k - 1) <= 1e-9 && Math.abs(z.x) <= 1e-6 && Math.abs(z.y) <= 1e-6);
    },
    _mapZoomChanged: function(id, value) {
        var rest = this._mapZoomAtRest(value);
        if (rest) delete this._mapZooms[id]; else this._mapZooms[id] = {k: value.k, x: value.x, y: value.y};
        var el = this._els[id], b = el && el.querySelector('.aov-zoom-reset');
        if (b) b.hidden = rest;
    },
    // Public: bring a map back to its fitted view.
    resetZoom: function(id) {
        var view = this.views[id];
        delete this._mapZooms[id];
        if (!view) return Promise.resolve();
        try { view.signal(this._AOV_ZOOM, {k: 1, x: 0, y: 0}); } catch (err) { return Promise.resolve(); }
        return view.runAsync();
    },
    // The plot element as the positioned box the reset control is placed in:
    // vega-embed's stylesheet makes it one (`.vega-embed`), and where that
    // does not apply the runtime does. An htmx settle can take both away;
    // _restoreSettled gives them back.
    _positionedBox: function(el) {
        if (getComputedStyle(el).position === 'static') el.style.position = 'relative';
    },
    // The reset control, over the map's top-left corner (vega-embed empties
    // the element on every embed, so each embed adds it again). It reads the
    // plot by id and holds no view (view retention, R3). Its colours are the
    // page's text on the page's background, like the tooltip's, so it is
    // readable over any region colour and never takes a theme's primary
    // colour; aov.css adds the focus ring.
    _zoomResetControl: function(id, el, left, top) {
        var self = this;
        if (!el || el.querySelector('.aov-zoom-reset')) return;
        self._positionedBox(el);
        var look = self._surfaceLook(el);
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'aov-zoom-reset';
        b.hidden = true;
        b.textContent = self._texts(el)('reset_zoom');
        var st = b.style;
        st.position = 'absolute';
        st.left = (left + 6) + 'px';
        st.top = (top + 6) + 'px';
        st.zIndex = '1';
        st.width = 'auto';
        st.margin = '0';
        st.padding = '0.15em 0.6em';
        st.fontSize = '0.8em';
        st.lineHeight = '1.3';
        st.borderRadius = '0.25rem';
        st.border = '1px solid ' + look.border;
        st.backgroundColor = look.surface;
        st.color = look.color;
        st.cursor = 'pointer';
        b.addEventListener('click', function(event) {
            event.stopPropagation();
            self.resetZoom(id);
        });
        el.appendChild(b);
        self._nameControl(b, b.textContent);
    },

    onSignal: function(id, signal, callback) {
        this._settleWaiting(id);
        // A plot disposed before its embed resolved (to_node wires signals
        // in the embed's .then) has nothing to listen to. Listeners added
        // before a plot's first embed were already dropped by that embed.
        if (!(id in this._els)) return;
        // Kept per plot so re-embeds (resize, new layers) re-attach it
        this._signals[id] = this._signals[id] || [];
        this._signals[id].push({signal: signal, callback: callback});
        var view = this.views[id];
        if (view) this._attachSignal(view, signal, callback);
    },

    _attachSignal: function(view, signal, callback) {
        try {
            view.addSignalListener(signal, function(name, value) {
                callback(name, value, view);
            });
        } catch (e) { console.warn('AoV: cannot listen to signal', signal, e); }
    },

    // --- Frames: config(frame=…) (src/frame.jl) ---
    // A framed spec carries `_aov.frame` = {field, values, temporal,
    // interval (ms), loop, start} and a Vega-Lite parameter `aov_frame`, the
    // shown frame's value, which the first transform of every unit filters
    // on. The runtime owns the player: the play/pause button, slider and
    // frame label after the plot, the timer, and the shown frame, kept per
    // plot across re-embeds (resize, theme, picker, update_spec).
    _FRAME_PARAM: 'aov_frame',
    _framed: function(spec) { return !!(spec && spec._aov && spec._aov.frame); },
    // Set up (or drop) the player for the spec an embed is about to show;
    // returns the promise of its frame plan, or null for an unframed spec.
    _frameSetup: function(id, el, spec, opts) {
        var meta = spec && spec._aov && spec._aov.frame;
        if (!meta) {
            this._frameStop(id);
            var old = this._frames[id];
            if (old && old.box) old.box.remove();
            delete this._frames[id];
            return null;
        }
        var st = this._frames[id];
        if (!st) {
            st = this._frames[id] = {index: meta.start || 0, playing: false, timer: null, box: null};
        } else if (st.values) {
            // The same plot with a new spec: keep showing the same frame when
            // it is still one.
            var at = this._frameIndex(meta.values, st.values[st.index]);
            st.index = at !== -1 ? at : Math.min(st.index, meta.values.length - 1);
        }
        st.values = meta.values;
        st.meta = meta;
        this._frameControls(id, el);
        return this._framePlan(id, spec, opts);
    },
    _frameIndex: function(values, value) {
        var key = JSON.stringify(value);
        for (var i = 0; i < values.length; i++) if (JSON.stringify(values[i]) === key) return i;
        return -1;
    },
    // The scale domains and map projection fits of all frames together. The
    // compiled spec runs headless once per frame; each data-driven scale
    // domain, and the features of each fitted projection, are unioned. So a
    // colour means the same value in every frame, axes do not jump and a map
    // keeps its framing, whatever the marks compute (stacked bars, Vega-Lite
    // density or regression transforms). Only the data runs per frame
    // (_framePlanView), not the marks. A spec with neither a data-driven scale
    // nor a fitted projection needs no run at all. Resolves to null when it
    // cannot be computed; the frames then re-fit their scales one by one.
    _framePlan: function(id, spec, opts) {
        var self = this, meta = spec._aov.frame, view = null, P = this._FRAME_PARAM;
        function dataDriven(d) { return !!d && typeof d === 'object' && !Array.isArray(d) && !d.signal; }
        function discrete(t) { return t === 'ordinal' || t === 'band' || t === 'point'; }
        function token(v) { return v instanceof Date ? 'd' + v.getTime() : typeof v + ':' + v; }
        // The values of `dom` not yet in `acc`, each inserted after its
        // predecessor in `dom`: frames that order their values consistently
        // merge in that order.
        function merge(acc, dom) {
            var keys = acc.map(token), at = -1;
            dom.forEach(function(v) {
                var i = keys.indexOf(token(v));
                if (i === -1) { at++; acc.splice(at, 0, v); keys.splice(at, 0, token(v)); }
                else at = i;
            });
            return acc;
        }
        return Promise.resolve().then(function() {
            var s = self._cloneSpec(spec, false);
            // Domains do not depend on the size; a headless view has no container.
            delete s.autosize;
            if (s.width === 'container') s.width = self._FALLBACK_WIDTH;
            var vg = vegaLite.compile(s, {logger: vega.logger(vega.None)}).spec;
            (vg.data || []).forEach(function(d) {
                if (Array.isArray(d.values)) d.values = self._copyRows(d.values);
            });
            if (!(vg.signals || []).some(function(sig) { return sig.name === P; })) return null;
            var scales = (vg.scales || []).filter(function(sc) { return dataDriven(sc.domain); });
            var fitted = (vg.projections || []).map(function(p) { return !!(p.fit && p.fit.signal); });
            if (!scales.length && fitted.indexOf(true) === -1) return {domains: {}, fits: []};
            vg.signals = vg.signals.concat((vg.projections || []).filter(function(p, j) { return fitted[j]; })
                .map(function(p) { return {name: '__aov_frame_fit_' + vg.projections.indexOf(p), update: p.fit.signal}; }));
            view = new vega.View(vega.parse(self._framePlanView(vg)), {renderer: 'none', loader: opts && opts.loader || undefined});
            var domains = {}, fits = fitted.map(function() { return {seen: new Set(), points: {}, features: []}; });
            var collect = function() {
                scales.forEach(function(sc) {
                    var scale = view.scale(sc.name);
                    if (!scale) return;
                    var d = scale.domain(), acc = domains[sc.name];
                    if (discrete(sc.type)) { domains[sc.name] = merge(acc || [], d); return; }
                    // A diverging scale (`domainMid`) reads [lo, mid, hi]; its
                    // fixed domain is [lo, hi], and Vega puts the midpoint back.
                    var n = sc.domainMid != null ? 3 : 2;
                    if (d.length !== n) return;
                    var lo = +d[0], hi = +d[n - 1];
                    if (!isFinite(lo) || !isFinite(hi)) return;
                    domains[sc.name] = acc ? [Math.min(acc[0], lo), Math.max(acc[1], hi)] : [lo, hi];
                });
                fitted.forEach(function(on, j) {
                    if (!on) return;
                    var f = fits[j];
                    (function add(x) {
                        if (!x) return;
                        if (Array.isArray(x)) { x.forEach(add); return; }
                        if (x.type === 'FeatureCollection') { (x.features || []).forEach(add); return; }
                        if (f.seen.has(x)) return;
                        f.seen.add(x);
                        // Point features are rebuilt every run: one per position.
                        if (x.geometry && x.geometry.type === 'Point') {
                            var key = JSON.stringify(x.geometry.coordinates);
                            if (f.points[key]) return;
                            f.points[key] = true;
                        }
                        f.features.push(x);
                    })(view.signal('__aov_frame_fit_' + j));
                });
            };
            var i = 0;
            var next = function() {
                if (i >= meta.values.length) return;
                view.signal(P, meta.values[i++]);
                return view.runAsync().then(function() { collect(); return next(); });
            };
            return next().then(function() {
                scales.forEach(function(sc) {
                    var d = domains[sc.name];
                    if (d && discrete(sc.type) && sc.domain.sort === true) d.sort(vega.ascending);
                });
                return {domains: domains, fits: fits.map(function(f) {
                    return f.features.length ? {type: 'FeatureCollection', features: f.features} : null;
                })};
            });
        }).catch(function(err) {
            console.error('AoV: plot "' + id + '": could not compute the scales its frames share, so each frame fits its own:', err);
            return null;
        }).then(function(plan) {
            if (view) view.finalize();
            return plan;
        });
    },
    // The compiled spec `vg` (the frame plan's own copy, changed in place)
    // cut down to what the plan reads: the top-level scale domains and the
    // features each fitted projection fits. Marks, axes, legends and titles
    // feed neither, and neither does a projection's fit itself, which only
    // places marks. Kept, they were the plan's whole cost: a map's outlines
    // went through the projection twice per frame, for the fit and for the
    // marks' bounds (snag `frame-plan-repla-b3f8cee5`: 145 frames of 16 states
    // with 28,902 vertices took 3 s, the data alone 0.1 s). A geopoint
    // transform (lon/lat marks on a map) only adds the marks' pixel
    // positions, so it goes too unless something left reads them; then a
    // projection nothing left names loses its fit. Anything else that names
    // a projection keeps it fitted, so what it computes is unchanged.
    _framePlanView: function(vg) {
        // Whether the JSON `text` mentions `name` as a string (a field, a
        // projection), inside an expression too: datum["f"] (escaped there
        // as datum[\"f\"]), 'f', datum.f.
        function names(text, name) {
            var q = String(name).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
            return new RegExp('\\\\?"' + q + '\\\\?"|\'' + q + '\'|datum\\.' + q + '\\b').test(text);
        }
        delete vg.marks;
        delete vg.axes;
        delete vg.legends;
        delete vg.title;
        (vg.data || []).forEach(function(d) {
            (d.transform || []).slice().forEach(function(t) {
                if (t.type !== 'geopoint') return;
                var rest = JSON.stringify(vg, function(k, v) { return v === t ? undefined : v; });
                if (!(t.as || ['x', 'y']).some(function(f) { return names(rest, f); })) d.transform.splice(d.transform.indexOf(t), 1);
            });
        });
        var rest = JSON.stringify(Object.assign({}, vg, {projections: undefined}));
        (vg.projections || []).forEach(function(p) { if (p.fit && !names(rest, p.name)) delete p.fit; });
        return vg;
    },
    // `opts` whose compiled spec shows the current frame with the plan's
    // shared domains and projection fits.
    _withFrame: function(id, opts, plan) {
        var self = this, st = this._frames[id];
        if (!st) return opts;
        var patch = opts.patch;
        return Object.assign({}, opts, {patch: function(vg) {
            if (typeof patch === 'function') vg = patch(vg);
            var value = st.values[st.index];
            (vg.signals || []).forEach(function(sig) { if (sig.name === self._FRAME_PARAM) sig.value = value; });
            if (!plan) return vg;
            (vg.scales || []).forEach(function(sc) {
                var d = plan.domains[sc.name];
                if (d && sc.domain && typeof sc.domain === 'object' && !Array.isArray(sc.domain) && !sc.domain.signal) {
                    sc.domain = d.slice();
                }
            });
            (vg.projections || []).forEach(function(p, j) {
                if (!plan.fits[j] || !(p.fit && p.fit.signal)) return;
                var name = '__aov_frame_fit_' + j;
                vg.signals = (vg.signals || []).concat([{name: name, value: plan.fits[j]}]);
                p.fit = {signal: name};
            });
            return vg;
        }});
    },
    // A view embedded while the shown frame changed (a click during an
    // embed) catches up with it.
    _frameSync: function(id, view) {
        var st = this._frames[id];
        if (!st) return;
        var want = st.values[st.index];
        try {
            if (JSON.stringify(view.signal(this._FRAME_PARAM)) !== JSON.stringify(want)) {
                view.signal(this._FRAME_PARAM, want);
                view.runAsync();
            }
        } catch (e) { console.error('[' + id + '] frame', e); }
    },
    // The player after the plot (after its scroll frame, so it never scrolls
    // away with a wide plot). One element per plot id, reused by a same-id
    // re-render; its listeners look the plot up by id.
    _frameControls: function(id, el) {
        var self = this, st = this._frames[id];
        var host = el && el.parentElement && el.parentElement.classList.contains('aov-plot-area') ? el.parentElement : el;
        if (!host || !host.parentNode) return;
        var box = host.nextElementSibling;
        if (!box || box.getAttribute('data-aov-frame-for') !== id) {
            box = document.createElement('div');
            box.className = 'aov-frame';
            box.setAttribute('data-aov-frame-for', id);
            // The layout also holds on runtime-only pages, which load no aov.css.
            box.style.display = 'flex';
            box.style.alignItems = 'center';
            box.style.gap = '0.5em';
            var play = document.createElement('button');
            play.type = 'button';
            play.className = 'aov-frame-play';
            var slider = document.createElement('input');
            slider.type = 'range';
            slider.className = 'aov-frame-slider';
            slider.min = '0';
            slider.step = '1';
            var out = document.createElement('output');
            out.className = 'aov-frame-value';
            box.appendChild(play);
            box.appendChild(slider);
            box.appendChild(out);
            play.addEventListener('click', function() {
                var cur = self._frames[id];
                if (cur && cur.playing) self.pauseFrames(id); else self.playFrames(id);
            });
            slider.addEventListener('input', function() {
                var index = +slider.value;
                self.pauseFrames(id);
                self.setFrame(id, index);
            });
            host.insertAdjacentElement('afterend', box);
        }
        st.box = box;
        var range = box.querySelector('.aov-frame-slider');
        range.max = String(st.values.length - 1);
        this._nameControl(range, st.meta.field);
        this._frameRender(id);
    },
    // A frame value as the player shows it: a midnight timestamp as its date.
    _frameLabel: function(v) {
        var m = typeof v === 'string' && /^(\d{4}-\d{2}-\d{2})T00:00(:00(\.0+)?)?$/.exec(v);
        return m ? m[1] : String(v);
    },
    _frameRender: function(id) {
        var st = this._frames[id];
        if (!st || !st.box) return;
        var text = this._texts(st.box), word = text(st.playing ? 'pause' : 'play');
        var play = st.box.querySelector('.aov-frame-play');
        var range = st.box.querySelector('.aov-frame-slider');
        var out = st.box.querySelector('.aov-frame-value');
        play.textContent = st.playing ? '⏸︎' : '▶︎';
        this._nameControl(play, word);
        play.title = word;
        var label = this._frameLabel(st.values[st.index]);
        range.value = String(st.index);
        range.setAttribute('aria-valuetext', label);
        out.textContent = label;
    },
    // Public: show frame `index` (0-based) of framed plot `id`.
    setFrame: function(id, index) {
        var st = this._frames[id];
        if (!st) return Promise.resolve();
        st.index = Math.max(0, Math.min(st.values.length - 1, Math.round(+index) || 0));
        this._frameRender(id);
        var view = this.views[id];
        if (!view) return Promise.resolve();
        try { view.signal(this._FRAME_PARAM, st.values[st.index]); }
        catch (e) { console.error('[' + id + '] frame', e); return Promise.resolve(); }
        return view.runAsync();
    },
    // Public: step through the frames, one every `interval` ms; from the
    // last frame, play starts over at the first. Without `loop` it stops
    // on the last frame.
    playFrames: function(id) {
        var self = this, st = this._frames[id];
        if (!st || st.playing) return;
        st.playing = true;
        if (st.index >= st.values.length - 1) self.setFrame(id, 0); else self._frameRender(id);
        var tick = function() {
            if (self._frames[id] !== st || !st.playing) return;
            var next = st.index + 1;
            if (next >= st.values.length) {
                if (!st.meta.loop) { self.pauseFrames(id); return; }
                next = 0;
            }
            var again = function() {
                if (self._frames[id] === st && st.playing) st.timer = setTimeout(tick, st.meta.interval);
            };
            self.setFrame(id, next).then(again, again);
        };
        st.timer = setTimeout(tick, st.meta.interval);
    },
    // Public: stop playing; the shown frame stays.
    pauseFrames: function(id) {
        this._frameStop(id);
        this._frameRender(id);
    },
    _frameStop: function(id) {
        var st = this._frames[id];
        if (!st) return;
        st.playing = false;
        if (st.timer) clearTimeout(st.timer);
        st.timer = null;
    },
    _refuseFramed: function(fn, id) {
        var cur = this._cur[id];
        if (!cur || !this._framed(cur.spec)) return false;
        console.error('AoV.' + fn + ': plot "' + id + '" is a frame animation (config(frame=…)), whose ' +
            'frames and shared scales come from all of its rows, so rows cannot be changed in place: send ' +
            'update_spec(id, spec) with the new rows instead. Data left unchanged.');
        return true;
    },

    // --- Cell charts: cell_charts(spec) (src/cell_charts.jl) ---
    // A table column of small charts is a figure stepped one frame per table
    // row key (config(frame=…) lowering). `cellColumn` registers the column's
    // figure once per page; each cell (`AoV.cell(el)`: el carries the column
    // id in data-aov-cells and its key as JSON in data-aov-key) gets its own
    // light vega.View of the column's Vega, parsed once per column and host
    // theme, fed only its own rows. The frame plan pins every scale to what
    // all keys share, except the axes the figure unlinks (`_aov.cells.own`).
    // Cells near the viewport draw first; the rest draw while the browser is
    // idle, so a printed page has them all. Cells are no plots: their views
    // live in _cellViews (element → {view, colId, theme}), not in the
    // per-plot maps, and the removal sweep finalizes the view of a cell that
    // left the page.
    _cellCols: {},
    _cellWaiting: {},
    _cellViews: null,
    _cellPending: null,
    cellColumn: function(colId, spec) {
        var self = this;
        spec = self._cloneSpec(spec, true);
        var known = self._cellCols[colId];
        // The same column sent again with a re-rendered row keeps its parsed Vega.
        if (!known || JSON.stringify(known.spec) !== JSON.stringify(spec)) {
            self._cellCols[colId] = {spec: spec, plan: null, built: {}, inline: null};
        }
        var waiting = self._cellWaiting[colId] || [];
        delete self._cellWaiting[colId];
        waiting.forEach(function(el) { self._drawCell(el); });
    },
    cell: function(el) {
        var self = this;
        if (!el) return;
        self._watchRemovals();
        self._watchTheme();
        if (!self._cellViews) {
            self._cellViews = new Map();
            self._cellPending = new Set();
            if (typeof IntersectionObserver !== 'undefined') {
                self._cellIO = new IntersectionObserver(function(entries) {
                    entries.forEach(function(e) { if (e.isIntersecting) self._takeCell(e.target); });
                }, {rootMargin: '100% 0px'});
            }
            window.addEventListener('beforeprint', function() { self._cellPending.forEach(function(c) { self._takeCell(c); }); });
            self._cellTotals = new Map();
            if (typeof ResizeObserver !== 'undefined') {
                self._cellRO = new ResizeObserver(function() { self._cellAlignSoon(); });
            }
            if (document.fonts && document.fonts.addEventListener) {
                document.fonts.addEventListener('loadingdone', function() { self._cellAlignSoon(); });
            }
        }
        self._cellPending.add(el);
        if (self._cellIO) self._cellIO.observe(el);
        self._cellFillSoon();
        var td = el.closest ? el.closest('.aov-cells') : null;
        var total = td && td.querySelector(':scope > .aov-cell-total');
        if (total && !self._cellTotals.has(total)) {
            self._cellTotals.set(total, el.getAttribute('data-aov-cells'));
            if (self._cellRO) self._cellRO.observe(total);
        }
        self._cellAlignSoon();
    },
    // A column's totals share one slot, as wide as its widest total (the
    // stylesheet right-aligns each total in it with equal-width digits), so
    // every chart of the column starts at the same x, whatever the totals'
    // lengths and the page's font. A column is a column id within one
    // table. Measured in a task of its own: after cells arrive or leave, and
    // when a total changes size (a hidden table shown, web fonts loaded).
    // A table not laid out yet measures 0 and keeps its slots until then.
    _cellAlignSoon: function() {
        var self = this;
        if (self._cellAligning) return;
        self._cellAligning = setTimeout(function() { self._cellAligning = 0; self._cellAlign(); }, 0);
    },
    _cellAlign: function() {
        var columns = new Map();
        this._cellTotals.forEach(function(colId, total) {
            if (!total.isConnected) return;
            var table = total.closest('table'), byId = columns.get(table);
            if (!byId) columns.set(table, byId = {});
            (byId[colId] = byId[colId] || []).push(total);
        });
        var groups = [];
        columns.forEach(function(byId) { Object.keys(byId).forEach(function(id) { groups.push(byId[id]); }); });
        // Clear every slot, read every width, then set: one layout for all columns.
        groups.forEach(function(totals) { totals.forEach(function(t) { t.style.minWidth = ''; }); });
        var widths = groups.map(function(totals) {
            return totals.reduce(function(w, t) { return Math.max(w, t.getBoundingClientRect().width); }, 0);
        });
        groups.forEach(function(totals, i) {
            if (widths[i] > 0) totals.forEach(function(t) { t.style.minWidth = Math.ceil(widths[i]) + 'px'; });
        });
        this._cellAlignAxes();
    },
    _takeCell: function(el) {
        if (!this._cellPending.delete(el)) return;
        if (this._cellIO) this._cellIO.unobserve(el);
        this._drawCell(el);
    },
    // Draw the cells no one has scrolled to yet, a few per idle period.
    _cellFillSoon: function() {
        var self = this;
        if (self._cellFilling) return;
        self._cellFilling = true;
        var idle = window.requestIdleCallback ? function(fn) { window.requestIdleCallback(fn, {timeout: 1000}); } :
            function(fn) { setTimeout(fn, 50); };
        idle(function step() {
            var batch = [];
            self._cellPending.forEach(function(el) { if (batch.length < 8) batch.push(el); });
            batch.forEach(function(el) { self._takeCell(el); });
            if (self._cellPending.size) idle(step); else self._cellFilling = false;
        });
    },
    _drawCell: function(el) {
        var self = this;
        if (!el.isConnected) return;
        var colId = el.getAttribute('data-aov-cells'), col = self._cellCols[colId];
        if (!col) { (self._cellWaiting[colId] = self._cellWaiting[colId] || []).push(el); return; }
        var key;
        try { key = JSON.parse(el.getAttribute('data-aov-key')); }
        catch (err) { console.error('AoV: a cell of column "' + colId + '" has no readable key:', err); return; }
        if (!col.plan) col.plan = self._framePlan(colId, col.spec);
        var tip = self._themeOn(col.spec) ? self._tooltipTheme(el) : 'light';
        return Promise.all([col.plan, self._cellTooltip(tip)]).then(function(r) {
            return self._cellView(col, colId, el, key, r[0], r[1]);
        });
    },
    // The column's Vega for the host theme of `el`, parsed once: compiled as
    // vega-embed compiles a plot (the theme as the config the spec's own
    // config overrides), with the shared domains of `plan` pinned and its
    // inline datasets emptied. Their rows are kept per key (`col.inline`),
    // each with the rows that carry no key, which every cell draws.
    _cellRuntime: function(col, el, plan) {
        var spec = col.spec;
        var theme = this._themeOn(spec) ? this.hostThemeConfig(el) : null;
        var tkey = JSON.stringify(theme);
        if (col.built[tkey]) return col.built[tkey];
        var s = this._cloneSpec(spec, false);
        if (theme) this._hostInk(s, theme, el);
        var vg = this._passiveMarks(vegaLite.compile(s, theme ? {config: theme} : {}).spec);
        if (theme && !(s.config && s.config.legend && s.config.legend.symbolBaseFillColor !== undefined)) {
            this._stripHostLegendBaseFill(vg, theme.legend.symbolBaseFillColor);
        }
        this._tooltipNumbersPatch(vg, this._compactWords(spec));
        var own = (spec._aov && spec._aov.cells && spec._aov.cells.own) || [];
        if (plan) (vg.scales || []).forEach(function(sc) {
            var d = plan.domains[sc.name];
            if (!d || own.indexOf(sc.name) !== -1) return;
            if (sc.domain && typeof sc.domain === 'object' && !Array.isArray(sc.domain) && !sc.domain.signal) sc.domain = d.slice();
        });
        var field = spec._aov.frame.field, inline = [];
        (vg.data || []).forEach(function(d) {
            if (!Array.isArray(d.values)) return;
            var byKey = new Map(), shared = [];
            d.values.forEach(function(row) {
                var k = row && row[field];
                if (k === undefined || k === null || (typeof k === 'number' && !isFinite(k))) { shared.push(row); return; }
                var tok = JSON.stringify(k);
                if (!byKey.has(tok)) byKey.set(tok, []);
                byKey.get(tok).push(row);
            });
            inline.push({name: d.name, byKey: byKey, shared: shared});
            d.values = [];
        });
        col.inline = inline;
        return (col.built[tkey] = {runtime: vega.parse(vg), theme: tkey});
    },
    // vega-embed's tooltip handler for `theme`, the one every AoV plot in that
    // look shows: vega-embed exports no constructor for it, so a view embedded
    // once into a detached element hands it over. A cell's view takes it when
    // it is built: setting a handler on a drawn view resets its renderer and
    // leaves it blank.
    _cellTooltip: function(theme) {
        if (!this._cellTips[theme]) {
            this._cellTips[theme] = vegaEmbed(document.createElement('div'), {},
                    {mode: 'vega', renderer: 'none', actions: false, tooltip: {theme: theme}})
                .then(function(r) { var handler = r.view.tooltip(); r.finalize(); return handler; })
                .catch(function(err) { console.error('AoV: cell charts show no tooltips:', err); return null; });
        }
        return this._cellTips[theme];
    },
    // The handler vega-embed installs for tooltip option `t` (a theme's
    // options, the default `undefined`, or an app's own handler), obtained as
    // _cellTooltip does; null when `t` turns tooltips off.
    _tooltipHandler: function(t) {
        if (t === false) return Promise.resolve(null);
        if (typeof t === 'function') return Promise.resolve(t);
        var opts = t && typeof t === 'object' ? t : {}, key = JSON.stringify(opts);
        if (!this._tipHandlers[key]) {
            this._tipHandlers[key] = vegaEmbed(document.createElement('div'), {},
                    {mode: 'vega', renderer: 'none', actions: false, tooltip: opts})
                .then(function(r) { var handler = r.view.tooltip(); r.finalize(); return handler; })
                .catch(function(err) { console.error('AoV: tooltips do not name each panel\'s axis title:', err); return null; });
        }
        return this._tipHandlers[key];
    },
    // Per-panel axis titles (`config(facet=(; ylabels, xlabels))`,
    // src/panel_labels.jl): `_aov.panelLabels` maps a channel to the column
    // whose value titles each panel's axis, the facet fields the panels were
    // written for, the axis titles they replace and the fields they title.
    _panelLabelsOf: function(spec) {
        var labels = spec && spec._aov && spec._aov.panelLabels;
        return labels && typeof labels === 'object' && Object.keys(labels).length ? labels : null;
    },
    // A row's panel title on channel record `L`, or `fallback` where the row
    // has none.
    _panelTitle: function(L, d, fallback) {
        var t = L && d ? d[L.field] : undefined;
        return t === null || t === undefined || t !== t || t === '' ? fallback : String(t);
    },
    // The tooltip of a hovered item, its rows named by the item's panel
    // title in place of the axis title they were written with: the estimate
    // row `Level (cm): median (95% interval)` reads `Cmax (ng/mL): median
    // (95% interval)`, a value row `Level (cm)` reads `Cmax (ng/mL)`. A
    // Vega-Lite tooltip's row titles are fixed text, and a Vega expression
    // cannot build an object key, so the rows are renamed here.
    _panelTooltip: function(base, labels) {
        var self = this;
        return function(handler, event, item, value) {
            return base.call(this, handler, event, item, self._panelTooltipValue(labels, item, value));
        };
    },
    _panelTooltipValue: function(labels, item, value) {
        if (!value || typeof value !== 'object' || Array.isArray(value)) return value;
        var self = this, d = item && item.datum, renames = [];
        Object.keys(labels).forEach(function(ch) {
            var L = labels[ch], t = self._panelTitle(L, d, null);
            if (t !== null) (L.titles || []).forEach(function(from) { if (from) renames.push([String(from), t]); });
        });
        if (!renames.length) return value;
        // Reserve the original keys so a renamed row cannot displace another.
        var out = Object.create(null), keys = Object.keys(value), suffix = this._tooltipSuffixes(keys, true);
        keys.forEach(function(k) {
            var plain = self._plainTooltipTitle(k), nk = k;
            for (var i = 0; i < renames.length; i++) {
                var from = renames[i][0], to = renames[i][1];
                if (plain === from || plain.indexOf(from + ': ') === 0) {
                    if (from !== to) {
                        nk = to + plain.slice(from.length);
                        nk += suffix(nk);
                    }
                    break;
                }
            }
            out[nk] = value[k];
        });
        return out;
    },
    // Vega-Lite keeps only the first row of each title. Give repeats distinct,
    // invisible keys, skipping any suffix that a later row already uses.
    // LOCKSTEP with _distinct_tooltip_titles and _tooltip_suffix in vl_helpers.jl.
    _tooltipSuffixes: function(keys, alreadyUsed) {
        var counts = new Map();
        keys.forEach(function(k) { if (k !== null) counts.set(k, alreadyUsed ? 1 : 0); });
        return function(k) {
            var n = counts.get(k) || 0, mark = '';
            if (n) {
                do {
                    mark = '\u2060' + n.toString(2).slice(1).replace(/0/g, '\u2060').replace(/1/g, '\u200c');
                    n++;
                } while (counts.has(k + mark));
                counts.set(k + mark, 1);
            }
            counts.set(k, n || 1);
            return mark;
        };
    },
    // The key Vega-Lite gives tooltip row `t`: its title (a multi-line one
    // joined by ', '), else, untitled, its column's name; null where AoV
    // cannot tell (a title that is no text, or the default title of an
    // aggregate, bin or time unit, which Vega-Lite words itself).
    _tooltipKey: function(t) {
        if (!t || typeof t !== 'object') return null;
        var title = t.title;
        if (typeof title === 'string' && title) return title;
        if (Array.isArray(title)) return title.join(', ');
        if (title !== undefined && title !== null && title !== false && title !== '') return null;
        if (typeof t.field !== 'string') return null;
        if ([t.aggregate, t.bin, t.timeUnit].some(function(v) { return v !== undefined && v !== null && v !== false && v !== ''; })) return null;
        return t.field;
    },
    // Tell apart the repeated titles of every tooltip list in `spec`, in
    // place: a spec an embed owns (a copy).
    _distinctTooltips: function(spec) {
        var self = this;
        this._eachEncoding(spec, 'tooltip', function(tt) {
            if (!Array.isArray(tt) || tt.length < 2) return;
            var keys = tt.map(self._tooltipKey), suffix = self._tooltipSuffixes(keys);
            keys.forEach(function(k, i) {
                if (k === null) return;
                var mark = suffix(k);
                if (!mark) return;
                var row = Object.assign({}, tt[i]);
                if (Array.isArray(row.title) && row.title.length) {
                    row.title = row.title.slice();
                    row.title[row.title.length - 1] = String(row.title[row.title.length - 1]) + mark;
                } else row.title = k + mark;
                tt[i] = row;
            });
        });
        return spec;
    },
    // Readout and panel labels compare displayed titles, without key suffixes.
    _plainTooltipTitle: function(s) {
        return typeof s === 'string' ? s.replace(/\u2060[\u2060\u200c]*$/, '') : s;
    },
    // After a picker remap: per-panel titles hold while their panels are the
    // ones they were written for (their facet fields are still facets) and the
    // axis still shows a field they were written for. Otherwise the axes read
    // their mapping's title again, and tooltips and the readout no longer
    // rename: an unfaceted plot has no panel, and another field's axis is not
    // the quantity the label column names.
    _fitPanelLabels: function(spec) {
        var labels = this._panelLabelsOf(spec);
        if (!labels) return spec;
        var self = this, facets = self._specFacetFields(spec);
        Object.keys(labels).forEach(function(ch) {
            var L = labels[ch], titled = [];
            self._eachEncoding(spec, ch, function(e) {
                if (e.axis && e.axis.title && typeof e.axis.title === 'object' && e.axis.title.expr !== undefined) titled.push(e);
            });
            var keep = (L.facet || []).every(function(f) { return facets.indexOf(f) !== -1; }) &&
                titled.every(function(e) { return (L.fields || []).indexOf(e.field) !== -1; });
            if (keep) return;
            titled.forEach(function(e) { delete e.axis.title; });
            delete labels[ch];
        });
        if (!Object.keys(labels).length) delete spec._aov.panelLabels;
        return spec;
    },
    // The facet fields of a spec: its facet operator's or facet encodings',
    // and each per-column-Y child's.
    _specFacetFields: function(spec) {
        var out = [], self = this;
        var push = function(d) { if (d && typeof d === 'object' && d.field !== undefined) out.push(self._fieldName(String(d.field))); };
        (function view(v) {
            if (!v || typeof v !== 'object') return;
            if (v.facet) { push(v.facet); push(v.facet.row); push(v.facet.column); }
            else if (v.encoding) { push(v.encoding.facet); push(v.encoding.row); push(v.encoding.column); }
            (v.hconcat || []).forEach(view);
        })(spec);
        // The panels of a per-row-Y stack or per-wrap-Y concat each stand
        // for a facet value.
        (this._panelKids(spec) || []).forEach(function(c) {
            Object.keys(c._aovPanel).forEach(function(f) { if (out.indexOf(f) === -1) out.push(f); });
        });
        return out;
    },
    // The panels of a facet given per-panel Y scales: a row facet's stack
    // (`vconcat`, `_per_row_y_vconcat!`) or a wrap's `concat`
    // (`_per_wrap_y_concat!`, src/to_vegalite.jl), every child recording the
    // facet value it shows as `_aovPanel`. Null for any other spec.
    _panelKids: function(spec) {
        if (!spec) return null;
        var keys = ['vconcat', 'concat'];
        for (var i = 0; i < keys.length; i++) {
            var kids = spec[keys[i]];
            if (Array.isArray(kids) && kids.length &&
                kids.every(function(c) { return c && typeof c === 'object' && c._aovPanel; })) return kids;
        }
        return null;
    },
    // Call f(encoding) on every `ch` encoding of a spec's units.
    _eachEncoding: function(node, ch, f) {
        var self = this;
        if (!node || typeof node !== 'object') return;
        if (node.encoding && node.encoding[ch] && typeof node.encoding[ch] === 'object') f(node.encoding[ch]);
        ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(k) {
            if (Array.isArray(node[k])) node[k].forEach(function(n) { self._eachEncoding(n, ch, f); });
        });
        if (node.spec) self._eachEncoding(node.spec, ch, f);
    },
    _cellView: function(col, colId, el, key, plan, tooltip) {
        var self = this;
        if (!el.isConnected) return;
        var built;
        try { built = self._cellRuntime(col, el, plan); }
        catch (err) { console.error('AoV: cell charts of column "' + colId + '" cannot be drawn:', err); return; }
        var prev = self._cellViews.get(el);
        if (prev) prev.view.finalize();
        var opts = {renderer: 'svg', container: el, hover: true};
        if (tooltip) opts.tooltip = tooltip;
        var view = new vega.View(built.runtime, opts);
        var tok = JSON.stringify(key);
        col.inline.forEach(function(ds) { view.data(ds.name, (ds.byKey.get(tok) || []).concat(ds.shared)); });
        view.signal(self._FRAME_PARAM, key);
        self._cellViews.set(el, {view: view, colId: colId, theme: built.theme});
        return view.runAsync().then(function() { self._cellAxis(colId, el, view, built.theme); return view; })
            .catch(function(err) { console.error('AoV: a cell of column "' + colId + '" cannot be drawn:', err); });
    },
    // The column's value axis in its header cell (`cell_charts(…; axis=true)`):
    // the x axis every cell shares, drawn once at the bottom of the column's
    // header and aligned with the cells' plot area (_cellAlign), so the
    // in-row charts can be read off. Its scale is the one a drawn cell uses
    // (the frame plan's shared domain after nice/zero), so the ticks sit
    // where the cells draw those values. Only a continuous x the cells share
    // gets one: a categorical x, or one the figure unlinks (`own`), has no
    // single axis. Drawn on a canvas, so the header's text, which the
    // table's CSV export and sorting read, stays its own; the header keeps
    // room for it in its bottom padding, below the sort caret.
    _CELL_AXIS_TYPES: {linear: 1, log: 1, pow: 1, sqrt: 1, symlog: 1, time: 1, utc: 1},
    _cellAxes: null,
    _cellAxis: function(colId, el, view, themeKey) {
        var self = this, col = self._cellCols[colId];
        if (!col || !el.isConnected) return;
        var cells = (col.spec._aov && col.spec._aov.cells) || {};
        if (cells.axis === false || (cells.own || []).indexOf('x') !== -1) return;
        var td = el.closest ? el.closest('td, th') : null, th = self._cellHeader(td);
        if (!th) return;
        var sc;
        try { sc = view.scale('x'); } catch (err) { return; }
        if (!sc || !self._CELL_AXIS_TYPES[sc.type]) return;
        var domain = sc.domain().map(function(d) { return +d; });
        var key = JSON.stringify([colId, sc.type, domain, themeKey]);
        self._cellAxes = self._cellAxes || new Map();
        var cur = self._cellAxes.get(th);
        if (cur && cur.key === key && cur.holder.isConnected) { cur.cell = el; return; }
        if (cur) { cur.view.finalize(); cur.holder.remove(); }
        var spec = col.spec, enc = self._cellXEncoding(spec);
        if (!enc) return;
        var theme = self._themeOn(spec) ? self.hostThemeConfig(el) : null;
        var cfg = JSON.parse(JSON.stringify(spec.config || {}));
        cfg.axis = Object.assign({}, cfg.axis || {}, {disable: false});
        var own = enc.axis && typeof enc.axis === 'object' ? enc.axis : {};
        var axis = Object.assign({}, own, {orient: 'top', title: null, grid: false, labelFlush: true, domain: true, ticks: true});
        // A header line of labels: about one per 60 px, unless the figure sets its own.
        if (own.values === undefined && own.tickCount === undefined) axis.tickCount = Math.max(2, Math.round(spec.width / 60));
        var vl = {width: spec.width, height: 0, padding: 0, autosize: {type: 'pad'}, data: {values: []},
            mark: {type: 'point', opacity: 0}, config: cfg, encoding: {x: {field: enc.field, type: enc.type, axis: axis,
                scale: {type: sc.type, domain: domain, nice: false, zero: false}}}};
        if (theme) self._hostInk(vl, theme);
        var holder = document.createElement('span');
        holder.className = 'aov-cell-axis';
        holder.setAttribute('aria-hidden', 'true');
        holder.style.cssText = 'position:absolute;bottom:0;left:0;pointer-events:none;line-height:0';
        if (getComputedStyle(th).position === 'static') th.style.position = 'relative';
        if (th.dataset.aovAxisPad === undefined) th.dataset.aovAxisPad = parseFloat(getComputedStyle(th).paddingBottom) || 0;
        if (self._cellRO) self._cellRO.observe(th);
        th.appendChild(holder);
        var axisView;
        try {
            var vg = vegaLite.compile(vl, theme ? {config: theme} : {}).spec;
            axisView = new vega.View(vega.parse(vg), {renderer: 'canvas', container: holder});
        } catch (err) { holder.remove(); console.error('AoV: the header axis of cell column "' + colId + '" cannot be drawn:', err); return; }
        var rec = {key: key, holder: holder, view: axisView, cell: el, colId: colId};
        self._cellAxes.set(th, rec);
        axisView.runAsync().then(function() { self._cellAlignSoon(); })
            .catch(function(err) { console.error('AoV: the header axis of cell column "' + colId + '" cannot be drawn:', err); });
    },
    // The x encoding a cell column's figure draws (the first unit with a
    // continuous x): its field, type and authored axis (format, values).
    _cellXEncoding: function(spec) {
        var found = null;
        (function walk(u, top) {
            if (found || !u || typeof u !== 'object') return;
            var enc = Object.assign({}, top || {}, u.encoding || {});
            if (u.mark && enc.x && enc.x.field && (enc.x.type === 'quantitative' || enc.x.type === 'temporal')) { found = enc.x; return; }
            (u.layer || []).forEach(function(l) { walk(l, enc); });
        })(spec, null);
        return found;
    },
    // The header cell above table cell `td`: the lowest header cell that
    // covers td's column alone (column and row spans counted).
    _cellHeader: function(td) {
        var table = td && td.closest('table');
        if (!table || !table.tHead) return null;
        var tr = td.parentElement, col = 0;
        for (var i = 0; i < tr.cells.length && tr.cells[i] !== td; i++) col += tr.cells[i].colSpan || 1;
        var taken = [], found = null;
        Array.prototype.forEach.call(table.tHead.rows, function(row, r) {
            var c = 0;
            Array.prototype.forEach.call(row.cells, function(cell) {
                while (taken[r] && taken[r][c]) c++;
                var span = cell.colSpan || 1, rows = cell.rowSpan || 1;
                for (var rr = r; rr < r + rows; rr++) {
                    taken[rr] = taken[rr] || [];
                    for (var cc = c; cc < c + span; cc++) taken[rr][cc] = true;
                }
                if (span === 1 && col === c) found = cell;
                c += span;
            });
        });
        return found;
    },
    // Each header axis at its cells' plot area: left where a cell of its
    // column starts in that table, its height kept free in the header's
    // bottom padding. Run with the totals' alignment, which moves the cells.
    _cellAlignAxes: function() {
        var self = this;
        if (!self._cellAxes) return;
        var place = [];
        self._cellAxes.forEach(function(rec, th) {
            if (!th.isConnected || !rec.holder.isConnected) {
                rec.view.finalize(); self._cellAxes.delete(th);
                if (self._cellRO) self._cellRO.unobserve(th);
                return;
            }
            var cell = rec.cell;
            if (!cell || !cell.isConnected || cell.closest('table') !== th.closest('table')) {
                cell = th.closest('table').querySelector('span.aov-cell[data-aov-cells="' + rec.colId + '"]');
                rec.cell = cell;
            }
            if (cell) place.push([rec, th, cell]);
        });
        // Read every position, then write: one layout for all axes.
        var at = place.map(function(p) {
            var cr = p[2].getBoundingClientRect(), hr = p[1].getBoundingClientRect();
            return {left: cr.left - hr.left - p[1].clientLeft, height: p[0].holder.offsetHeight, visible: cr.width > 0};
        });
        place.forEach(function(p, i) {
            if (!at[i].visible) return;
            p[0].holder.style.left = Math.round(at[i].left) + 'px';
            p[1].style.paddingBottom = (+p[1].dataset.aovAxisPad + at[i].height + 2) + 'px';
        });
    },
    // Redraw the cells of every column whose host theme changed (refreshTheme).
    _refreshCellThemes: function() {
        var self = this;
        if (!self._cellViews) return;
        var current = {};
        self._cellViews.forEach(function(c, el) {
            var col = self._cellCols[c.colId];
            if (!col || !el.isConnected) return;
            if (!(c.colId in current)) current[c.colId] = JSON.stringify(self._themeOn(col.spec) ? self.hostThemeConfig(el) : null);
            if (current[c.colId] !== c.theme) self._drawCell(el);
        });
    },
    // Release the views of cells that left the page (the removal sweep).
    _sweepCells: function() {
        var self = this;
        if (!self._cellViews) return;
        self._cellViews.forEach(function(c, el) {
            if (el.isConnected) return;
            c.view.finalize();
            self._cellViews.delete(el);
        });
        self._cellPending.forEach(function(el) {
            if (el.isConnected) return;
            if (self._cellIO) self._cellIO.unobserve(el);
            self._cellPending.delete(el);
        });
        // A row that left can take its column's widest total with it.
        var left = false;
        self._cellTotals.forEach(function(colId, total) {
            if (total.isConnected) return;
            if (self._cellRO) self._cellRO.unobserve(total);
            self._cellTotals.delete(total);
            left = true;
        });
        if (left) self._cellAlignSoon();
    },

    // A click on a data mark reaches app code as a bubbling `aov:click`
    // event on the plot element with detail {id, datum, event}. Listen with
    // `document.addEventListener('aov:click', …)`. In htmx, give the request
    // its own empty element with the plot id in the filter, for example
    // `hx-trigger="aov:click[detail.id=='district-map'] from:body"`.
    // Listening on body keeps the trigger working when a swap replaces the
    // plot element. Every new view gets the click listener, including after
    // resize, picker, theme and update_spec changes.
    // Legend, axis and title items have their own roles, and an empty facet
    // cell is a group ('scope'). None of them is reported.
    // A nearest-point overlay item's datum is the scenegraph item
    // of the point under it, whose own datum is the row. On touch input a
    // long press is the click and a tap is not (see _attachTouch), so the
    // click a browser sends after a touch is not reported here.
    // A press whose pointer moved more than _CLICK_SLOP px (a pen's:
    // _TOUCH_SLOP) before its release was a drag, not a click, and is not
    // reported either. Vega sends a click whenever the release lands on the
    // item the press picked, and a pan (a scale-bound interval, a map's
    // projection) moves that item along with the pointer, so a drag that
    // starts on a large mark usually ends on it again.
    _CLICK_SLOP: 4,
    _attachClick: function(id, view) {
        var self = this, press = null;
        var moved = function(event) {
            var dx = event.clientX - press.x, dy = event.clientY - press.y;
            return dx * dx + dy * dy > press.slop * press.slop;
        };
        view.addEventListener('pointerdown', function(event) {
            press = {x: event.clientX, y: event.clientY, moved: false,
                slop: event.pointerType === 'pen' ? self._TOUCH_SLOP : self._CLICK_SLOP};
        });
        // A drag that wanders off and comes back before release is a drag too.
        view.addEventListener('pointermove', function(event) {
            if (press && !press.moved && moved(event)) press.moved = true;
        });
        view.addEventListener('click', function(event, item) {
            var dragged = press && (press.moved || moved(event));
            press = null;
            if (dragged || self._fromTouch(id, event)) return;
            if (!item || !item.mark || item.mark.role !== 'mark') return;
            var datum = item.datum;
            while (datum && datum.mark && datum.mark.marktype && datum.datum) datum = datum.datum;
            var el = self._els[id];
            if (!datum || !el) return;
            el.dispatchEvent(new CustomEvent('aov:click', {bubbles: true,
                detail: {id: id, datum: Object.assign({}, datum), event: event}}));
            self._clickSelect(id, datum, event);
        });
    },

    _dispatch: function(id, name, detail) {
        var el = this._els[id];
        if (el) el.dispatchEvent(new CustomEvent(name, {bubbles: true, detail: detail}));
    },
    // The row a data-mark item was drawn from, as `_attachClick` reads it;
    // null for legend, axis and title items and an empty facet cell.
    _markRow: function(item) {
        if (!item || !item.mark || item.mark.role !== 'mark') return null;
        var datum = item.datum;
        while (datum && datum.mark && datum.mark.marktype && datum.datum) datum = datum.datum;
        return datum || null;
    },

    // Hovering a data mark reaches app code as a bubbling `aov:hover` event
    // on the plot element, detail {id, datum, event}; leaving it sends
    // `aov:hoverend`, detail {id, datum, event}. Moving from one mark to the
    // next sends the old mark's hoverend, then the new mark's hover. The
    // marks are the ones `aov:click` reports: on a scatter with tooltips the
    // nearest point. Vega reports an item change as mouseout then mouseover
    // in one go, so a mouseout ends the hover only if no mouseover of the
    // same row follows it; leaving the plot element ends it at once, which
    // also covers a view replaced while the pointer was over it. A finger
    // hovers by a tap instead (see _attachTouch): a finger dragging over
    // the plot hovers nothing, though it can move the readout.
    _attachHover: function(id, view) {
        var self = this, el = self._els[id];
        view.addEventListener('mouseover', function(event, item) {
            var row = self._markRow(item);
            if (row && !self._fromTouch(id, event)) self._hoverStart(id, row, event);
        });
        view.addEventListener('mouseout', function(event, item) {
            if (self._markRow(item) && !self._fromTouch(id, event)) self._hoverLeave(id, event);
        });
        if (el && !el._aovHoverLeave) {
            el._aovHoverLeave = true;
            el.addEventListener('pointerleave', function(event) {
                if (self._els[id] === el && !self._fromTouch(id, event)) self._hoverEnd(id, event);
            });
        }
    },
    _hoverStart: function(id, row, event) {
        var h = this._hovers[id];
        if (h && h.row === row) { h.leaving = false; return; }
        if (h) this._hoverEnd(id, event);
        // Each event carries its own copy of the row, as aov:click does.
        h = this._hovers[id] = {row: row, leaving: false, key: null};
        this._dispatch(id, 'aov:hover', {id: id, datum: Object.assign({}, row), event: event});
        // A readout along the link key announces the x it shows itself.
        h.key = this._readoutOwnsLink(id) ? null : this._announce(id, row);
        // So does a readout for the figure's own tables (_readoutOwnsData).
        if (!this._link(id) && !this._readoutOwnsData(id)) {
            var rows = this._dataKeysOf(id, row);
            h.data = rows.length ? this._announceData(id, rows) : null;
        }
    },
    _hoverLeave: function(id, event) {
        var self = this, h = self._hovers[id];
        if (!h) return;
        h.leaving = true;
        Promise.resolve().then(function() {
            if (self._hovers[id] === h && h.leaving) self._hoverEnd(id, event);
        });
    },
    _hoverEnd: function(id, event) {
        var h = this._hovers[id];
        if (!h) return;
        delete this._hovers[id];
        this._dispatch(id, 'aov:hoverend', {id: id, datum: Object.assign({}, h.row), event: event});
        if (h.key !== null) this._announceKey(id, null);
        if (h.data) this._announceData(id, []);
    },

    // --- Touch input ---
    // A finger has no hover, and Vega picks a canvas mark only on
    // pointermove, which a tap never sends: a tap's click names no mark,
    // and a tooltip shows only while a finger drags over its mark, under
    // the finger. So the runtime reads touches itself, through Vega's
    // touchstart, for which Vega picks the item under the finger (canvas
    // and SVG alike):
    // - A tap on a data mark opens its tooltip above the finger and hovers
    //   its row (`aov:hover`, link groups), as a mouse over the mark does.
    //   Both stay after the finger lifts and follow the tapped spot when the
    //   page scrolls. They end (`aov:hoverend`) on a tap on empty plot
    //   space, a press outside the plot, a finger dragging on the plot, or
    //   once the tapped spot leaves the visible area; a tap on another mark
    //   moves them there.
    // - A long press on a data mark (_TOUCH_HOLD_MS, the finger within
    //   _TOUCH_SLOP px) opens them too and is the mark's click: one
    //   `aov:click`, detail.event the touchstart. The context menu over the
    //   mark and the click the browser sends on release are suppressed.
    // - A tap never sends `aov:click`, so the tooltip can be read before an
    //   app acts on the mark. Scrolling and pinch zoom that start on the
    //   plot keep working: no touchstart or touchmove is prevented, and the
    //   plot sets no touch-action, except as follows.
    // - On a figure with a readout (_attachReadout), a finger sliding
    //   sideways moves the readout as a mouse does, until it lifts. Such a
    //   plot leaves the browser vertical swipes and pinches (`touch-action`),
    //   but only while a sideways swipe on it would scroll nothing
    //   (_syncReadoutInput). A tap on empty plot space shows the readout
    //   there. It stays, like a tapped tooltip, until a press outside the
    //   plot or a finger dragging on it.
    // Mouse input is unchanged, and so is a pen that hovers.
    _TOUCH_HOLD_MS: 500,
    _TOUCH_SLOP: 10,
    _TOUCH_TIP_GAP: 24,
    _attachTouch: function(id, view) {
        var self = this, t = self._touches[id];
        // A press or an open tooltip holds an item of the view a re-embed replaced.
        if (t && t.press && t.press.view !== view) self._touchCancel(id);
        if (t && t.tip && t.tip.view !== view) self._touchClose(id, null);
        view.addEventListener('touchstart', function(event, item) {
            self._touchStart(id, view, event, item);
        });
        self._attachTouchElement(id, self._els[id]);
    },
    // The plot element's own touch listeners, attached once per element and
    // kept across re-embeds. They are made here, apart from _attachTouch: the
    // closures one function call creates share one scope, so a listener made
    // beside the touchstart handler above would hold its `view`, and the
    // element would keep its first embed's view (data, dataflow, scenegraph)
    // reachable after every re-embed and after dispose (snag
    // attachtouch-clos-f2d7a0dc). A listener the element holds never closes
    // over a view; it reaches the plot's current state by id.
    _attachTouchElement: function(id, el) {
        var self = this;
        if (!el || el._aovTouch) return;
        el._aovTouch = true;
        var mine = function() { return self._els[id] === el; };
        el.addEventListener('touchmove', function(event) { if (mine()) self._touchMove(id, event); }, {passive: true});
        el.addEventListener('touchend', function(event) { if (mine()) self._touchEnd(id, event); });
        el.addEventListener('touchcancel', function() {
            if (!mine()) return;
            self._touchCancel(id);
            self._slideEnd(id);
        }, {passive: true});
        el.addEventListener('contextmenu', function(event) { if (mine()) self._touchMenu(id, event); });
    },
    _touchStart: function(id, view, event, item) {
        var self = this, el = self._els[id], p = event.changedTouches && event.changedTouches[0];
        var t = self._touches[id] || (self._touches[id] = {press: null, tip: null, slide: null, emulatedAt: 0, heldAt: 0});
        self._touchCancel(id);
        self._slideEnd(id);
        // For the next swipe, should what scrolls have changed unnoticed: the
        // browser has read this one's touch-action already.
        self._syncReadoutInput(id);
        // A second finger (a pinch) presses nothing.
        if (!p || (event.touches && event.touches.length > 1)) return;
        if (el && !el._aovTouchStyled) {
            // No text selection or iOS callout over the plot on a long press.
            el._aovTouchStyled = true;
            el.style.setProperty('-webkit-touch-callout', 'none');
            el.style.setProperty('-webkit-user-select', 'none');
            el.style.setProperty('user-select', 'none');
        }
        var press = t.press = {view: view, item: item, row: self._markRow(item), x: p.clientX, y: p.clientY,
            event: event, held: false, timer: null};
        if (press.row) press.timer = setTimeout(function() {
            if (t.press === press) self._touchHold(id);
        }, self._TOUCH_HOLD_MS);
    },
    _touchMove: function(id, event) {
        var t = this._touches[id], press = t && t.press, p = event.changedTouches && event.changedTouches[0];
        if (t && t.slide) { if (p) this._slideTo(id, p.clientX); return; }
        if (!press) return;
        var dx = p ? p.clientX - press.x : 0, dy = p ? p.clientY - press.y : 0;
        if (p && event.touches.length < 2 && dx * dx + dy * dy <= this._TOUCH_SLOP * this._TOUCH_SLOP) return;
        // A finger dragging on the plot (a scroll, a pan, a pinch) presses
        // nothing and closes the plot's tooltip, or the readout a tap showed.
        this._touchCancel(id);
        this._touchClose(id, event);
        var st = this._readouts[id];
        if (st && st.held) this._readoutHide(id, true);
        if (st && st.slides && event.touches.length < 2 && Math.abs(dx) > Math.abs(dy)) {
            t.slide = {y: press.y};
            this._slideTo(id, p.clientX);
        }
    },
    // The readout under a finger that slides sideways. The finger keeps the
    // height it was put down at, so its panel, and past the first or last
    // panel's edge it stays at that edge.
    _slideTo: function(id, clientX) {
        var st = this._readouts[id], view = this.views[id], f = st && st.plan && view && this._readoutFrame(view);
        if (!f) return;
        var span = this._readoutSpan(this._readoutScopes(view, st.plan));
        if (!span) return;
        var x = Math.max(span.x, Math.min(span.x + span.width, clientX - f.left));
        this._readoutAt(id, view, f, x, this._touches[id].slide.y - f.top, null);
    },
    _slideEnd: function(id) {
        var t = this._touches[id];
        if (!t || !t.slide) return;
        t.slide = null;
        this._readoutHide(id, true);
    },
    _touchEnd: function(id, event) {
        var self = this, t = self._touches[id], press = t && t.press;
        self._slideEnd(id);
        if (!press) return;
        self._touchCancel(id);
        // A long press was the click, and a tap on a mark is none: the
        // browser sends neither its click nor the mouse events it emulates
        // after a touch, whose mouseout over a mark (SVG) would hide the
        // tooltip and end the hover again. A touchend the browser does not
        // let us cancel still gets them (see _fromTouch).
        if (press.held || press.row) {
            if (event.cancelable) event.preventDefault(); else t.emulatedAt = Date.now();
        }
        if (press.held) return;
        // A tap. It takes effect once the browser has sent the pointer
        // events that end the touch, whose mouseout hides a tooltip Vega
        // showed while the finger moved.
        setTimeout(function() {
            if (self._touches[id] !== t) return;
            if (press.row) self._touchOpen(id, press);
            else if (t.tip) self._touchClose(id, event);
            else self._touchRead(id, press);
        }, 0);
    },
    // A tap on empty plot space shows the readout at its x; one on an axis or
    // a legend hides it.
    _touchRead: function(id, press) {
        var st = this._readouts[id];
        if (!st || !st.plan || this.views[id] !== press.view) return;
        this._readoutPointer(id, {clientX: press.x, clientY: press.y});
        st.held = !!st.at;
        if (st.held) this._watchTouchTips();
    },
    _touchHold: function(id) {
        var t = this._touches[id], press = t && t.press, el = this._els[id];
        if (!press || press.held || !press.row) return;
        press.held = true;
        clearTimeout(press.timer);
        t.heldAt = Date.now();
        // As with a mouse, the clicked mark is the hovered one.
        this._touchOpen(id, press);
        if (el) el.dispatchEvent(new CustomEvent('aov:click', {bubbles: true,
            detail: {id: id, datum: Object.assign({}, press.row), event: press.event}}));
        this._clickSelect(id, press.row, press.event);
    },
    // No context menu over a pressed mark. A browser that opens it before
    // _TOUCH_HOLD_MS (Android's long press) makes it the long press; one
    // that opens it on release (after the hold) is prevented as well.
    _touchMenu: function(id, event) {
        var t = this._touches[id];
        if (!t) return;
        if (t.press && t.press.row) {
            event.preventDefault();
            this._touchHold(id);
        } else if (t.heldAt && Date.now() - t.heldAt < 1000) event.preventDefault();
    },
    _touchCancel: function(id) {
        var t = this._touches[id];
        if (!t || !t.press) return;
        clearTimeout(t.press.timer);
        t.press = null;
    },
    // Whether a pointer or mouse event comes from a finger: its pointerType
    // says so, or it is one of the mouse events (and the click) a browser
    // emulates after a touch it did not let _touchEnd cancel, which carry
    // no pointerType.
    _fromTouch: function(id, event) {
        var t = this._touches[id];
        if (event && event.pointerType === 'touch') return true;
        return !!(t && t.emulatedAt && Date.now() - t.emulatedAt < 1000);
    },
    _touchOpen: function(id, press) {
        var t = this._touches[id], el = this._els[id];
        if (!t || !el || this.views[id] !== press.view) return;
        var st = this._readouts[id];
        if (st && st.held) this._readoutHide(id, true);
        var prev = t.tip, r = el.getBoundingClientRect();
        if (prev) prev.view._handler.handleTooltip({clientX: 0, clientY: 0}, prev.item, false);
        t.tip = {view: press.view, item: press.item, row: press.row, dx: press.x - r.left, dy: press.y - r.top};
        this._watchTouchTips();
        // Vega's own tooltip path: the embed's handler, its formatting and
        // theme, and the nearest point of a line or area under the finger.
        press.view._handler.handleTooltip({clientX: press.x, clientY: press.y}, press.item, true);
        this._placeTouchTip(press.x, press.y);
        this._hoverStart(id, press.row, press.event);
    },
    _touchClose: function(id, event) {
        var t = this._touches[id], tip = t && t.tip;
        if (!tip) return;
        t.tip = null;
        tip.view._handler.handleTooltip({clientX: 0, clientY: 0}, tip.item, false);
        var h = this._hovers[id];
        if (h && h.row === tip.row) this._hoverEnd(id, event);
    },
    _touchReset: function(id) {
        this._touchCancel(id);
        this._slideEnd(id);
        this._touchClose(id, null);
        delete this._touches[id];
    },
    // The part of the page the reader sees, in client coordinates: the
    // visual viewport. On a phone it is smaller than the layout viewport
    // (innerWidth × innerHeight) whenever the page is wider than the screen
    // (a desktop layout, a desktop-view page) or zoomed in.
    _visibleArea: function() {
        var vv = window.visualViewport;
        if (!vv) return {left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight};
        return {left: vv.offsetLeft, top: vv.offsetTop, right: vv.offsetLeft + vv.width, bottom: vv.offsetTop + vv.height};
    },
    // Move the shown tooltip next to client point (x, y), where a finger on
    // it does not cover it: above it, else beside it, else below it, inside
    // the visible area. Vega's tooltip handler puts it below and to the right.
    // The tooltip takes no touch: a finger on it reaches what is drawn
    // beneath, so where it covers another mark a tap or long press there
    // means that mark, as if the tooltip were not drawn, and elsewhere it is
    // a tap on empty plot space or a press outside the plot (snag
    // touch-tooltip-ta-73201237). Keep this for touch even when the embed
    // chooses a tooltip id other than the default styled in _watchTheme.
    _placeTouchTip: function(x, y) {
        var tip = document.querySelector('.vg-tooltip.visible');
        if (!tip) return;
        tip.style.pointerEvents = 'none';
        var b = tip.getBoundingClientRect(), w = b.width, h = b.height, g = this._TOUCH_TIP_GAP, v = this._visibleArea();
        var cx = Math.max(v.left, Math.min(v.right - w, x - w / 2)), cy = Math.max(v.top, Math.min(v.bottom - h, y - h / 2));
        var spots = [[cx, y - g - h], [x + g, cy], [x - g - w, cy], [cx, y + 2 * g]], at = [cx, Math.max(v.top, y - g - h)];
        for (var i = 0; i < spots.length; i++) {
            var s = spots[i];
            if (s[0] >= v.left && s[1] >= v.top && s[0] + w <= v.right && s[1] + h <= v.bottom) { at = s; break; }
        }
        tip.style.left = at[0] + 'px';
        tip.style.top = at[1] + 'px';
    },
    // Installed by the first tooltip or readout a tap opens: a press outside
    // its plot (any mouse press) closes it. A scroll, resize, pinch zoom or
    // pan moves a tooltip with the tapped spot and closes it once that spot
    // leaves the visible area; a readout sits in its plot.
    _watchTouchTips: function() {
        if (this._touchTipListeners) return;
        var self = this;
        var each = function(fn) {
            Object.keys(self._touches).forEach(function(id) {
                var t = self._touches[id], el = self._els[id];
                if (t && t.tip && el) fn(id, t.tip, el);
            });
        };
        var press = function(event) {
            each(function(id, tip, el) {
                if (event.pointerType === 'mouse' || !el.contains(event.target)) self._touchClose(id, event);
            });
            Object.keys(self._readouts).forEach(function(id) {
                var el = self._els[id];
                if (self._readouts[id].held && el && (event.pointerType === 'mouse' || !el.contains(event.target))) self._readoutHide(id, true);
            });
        };
        var follow = function(event) {
            var v = self._visibleArea();
            each(function(id, tip, el) {
                var r = el.getBoundingClientRect(), x = r.left + tip.dx, y = r.top + tip.dy;
                if (x < v.left || y < v.top || x > v.right || y > v.bottom) self._touchClose(id, event);
                else self._placeTouchTip(x, y);
            });
        };
        this._touchTipListeners = {press: press, follow: follow};
        document.addEventListener('pointerdown', press, true);
        window.addEventListener('scroll', follow, {capture: true, passive: true});
        window.addEventListener('resize', follow, {passive: true});
        if (window.visualViewport) {
            window.visualViewport.addEventListener('scroll', follow, {passive: true});
            window.visualViewport.addEventListener('resize', follow, {passive: true});
        }
    },

    // --- Keyed highlight ---
    // `AoV.highlight(id, match)` dims every mark of plot `id` whose row does
    // not match to 15 % of its opacity, as a legend selection does; a
    // legend selection and a highlight combine (a mark stays bright only if
    // it passes both). `match` is {field: value} or {field: [values]}
    // (values compare as strings; several fields must all match), or a
    // function datum => boolean. A row that has none of the match's fields
    // (a base map under linked points) is left alone. `AoV.clearHighlight(id)`
    // or `highlight(id, null)` removes it. The highlight is a Vega signal
    // the embedded layers test, so it repaints the live view: zoom, legend
    // selection and the canvas stay. It is kept per plot and re-applied by
    // every re-embed (resize, picker, theme, update_spec).
    _HIGHLIGHT_PARAM: 'aov_highlight',
    _highlightRev: 0,
    highlight: function(id, match) {
        var self = this;
        if (match === null || match === undefined) return self.clearHighlight(id);
        self._highlights[id] = {test: self._highlightTest(match), rev: ++self._highlightRev};
        self._showHighlight(id);
    },
    clearHighlight: function(id) {
        if (!this._highlights[id]) return;
        delete this._highlights[id];
        this._showHighlight(id);
    },
    _highlightTest: function(match) {
        if (typeof match === 'function') return function(d) { return !!match(d); };
        if (typeof match !== 'object') throw new TypeError('AoV.highlight: match is {field: value | [values]}, a function or null; got ' + match);
        var fields = Object.keys(match);
        // A set per field: a link group's hover can name every item of a group.
        var wanted = fields.map(function(f) {
            return new Set((Array.isArray(match[f]) ? match[f] : [match[f]]).map(String));
        });
        // A field the row lacks is not tested, so a row with none of them passes.
        return function(d) {
            for (var i = 0; i < fields.length; i++) {
                if (!d || !Object.prototype.hasOwnProperty.call(d, fields[i])) continue;
                if (!wanted[i].has(String(d[fields[i]]))) return false;
            }
            return true;
        };
    },
    _highlightValue: function(id) {
        var h = this._highlights[id];
        return h ? {id: id, rev: h.rev} : null;
    },
    _showHighlight: function(id) {
        var self = this;
        self.whenReady(id, function(view) {
            try {
                view.signal(self._HIGHLIGHT_PARAM, self._highlightValue(id)).runAsync();
            } catch (e) { self._console.error.call(console, '[' + id + '] AoV.highlight:', e); }
        });
    },
    // The expression function the highlight test calls: whether `datum`
    // stays bright under the highlight the signal value names.
    _registerHighlight: function() {
        if (this._highlightRegistered || typeof vega === 'undefined' || !vega.expressionFunction) return;
        var self = this;
        vega.expressionFunction('aovHighlighted', function(h, datum) {
            var hl = h && self._highlights[h.id];
            return !hl || hl.test(datum);
        });
        this._highlightRegistered = true;
    },
    // The opacity Vega-Lite draws a unit's marks at when its encoding sets
    // none, found as Vega-Lite's `initMarkdef` finds it: the mark's own
    // `opacity`; else the config's styles (the mark type, then each
    // `mark.style`, a later one winning), `config.<type>` and `config.mark`,
    // from the embed options' config under the spec's own, as vega-embed
    // merges them; else _defaultOpacity. null when what it finds is not a
    // number (an expression only Vega evaluates).
    _markOpacity: function(id, spec, u, mark, enc) {
        var opts = this._embedOpts[id], cfg = this._deepMerge((opts && opts.config) || {}, spec.config || {});
        var def = typeof u.mark === 'object' ? u.mark : {}, v = def.opacity;
        if (v === undefined) [mark].concat(def.style || []).forEach(function(s) {
            var st = cfg.style && cfg.style[s];
            if (st && st.opacity !== undefined) v = st.opacity;
        });
        if (v === undefined && cfg[mark]) v = cfg[mark].opacity;
        if (v === undefined && cfg.mark) v = cfg.mark.opacity;
        if (v === undefined) v = this._defaultOpacity(mark, enc);
        return typeof v === 'number' ? v : null;
    },
    // Vega-Lite's own default: 0.7 for a point, tick, circle or square mark
    // with no aggregate, Vega's 1 for any other.
    _defaultOpacity: function(mark, enc) {
        return ['point', 'tick', 'circle', 'square'].indexOf(mark) !== -1 && !Object.keys(enc).some(function(k) {
            return enc[k] && typeof enc[k] === 'object' && enc[k].aggregate;
        }) ? 0.7 : 1;
    },
    // The spec a view embeds, with the highlight signal (seeded with the
    // plot's current highlight) and each data layer's dimming condition.
    // A layer without an opacity encoding gets a condition whose else value
    // is the opacity Vega-Lite would draw it at (_markOpacity: 0.7 on scatter
    // points), so an unhighlighted plot looks as it would without AoV. That
    // else value is also what keeps the legend's symbols: Vega-Lite draws a
    // legend's symbols at the largest opacity the encoding names, and with
    // no else value that is Math.max(undefined, …), NaN, so a filled mark's
    // shape or size legend lost every symbol (snag `embedded-a-vega-646b8216`).
    // A mark opacity only Vega evaluates (an expression) keeps the bare
    // condition. A constant opacity and a legend selection's dimming are
    // extended; a data-driven or other conditional opacity, and composite
    // marks (boxplot, errorbar), are left alone, as the legend selection
    // leaves them.
    _withHighlight: function(id, spec) {
        var self = this, name = self._HIGHLIGHT_PARAM, DIM = 0.15;
        self._registerHighlight();
        spec.params = (spec.params || []).filter(function(p) { return p.name !== name; })
            .concat([{name: name, value: self._highlightValue(id)}]);
        var dimmed = name + ' !== null && !aovHighlighted(' + name + ', datum)';
        self._legendUnits(spec).forEach(function(info) {
            var u = info.unit, enc = info.encoding;
            if (self._compositeUnit(u)) return;
            var mark = self._markType(u);
            var op = enc.opacity, next;
            if (op === undefined) {
                var base = self._markOpacity(id, spec, u, mark, enc);
                next = base === null ? {condition: {test: dimmed, value: DIM * self._defaultOpacity(mark, enc)}} :
                    {condition: {test: dimmed, value: DIM * base}, value: base};
            } else if (u._aovLegend && u._aovLegend.dimmed && op.condition && !Array.isArray(op.condition)) {
                next = {condition: {test: {and: [op.condition.test, {not: dimmed}]}, value: op.condition.value},
                    value: op.value};
            } else if (op && typeof op.value === 'number' && op.condition === undefined && op.field === undefined) {
                next = {condition: {test: dimmed, value: DIM * op.value}, value: op.value};
            } else {
                return;
            }
            var extra = {opacity: next};
            // A heatmap's cells are stroked in their own colour, reaching into
            // their neighbours (`_heatmap_seams!`, src/to_vegalite.jl). Dimmed,
            // that overlap would draw a lattice, so a dimmed cell drops it.
            var style = typeof u.mark === 'object' ? u.mark.style : undefined;
            if (enc.stroke && [].concat(style || []).indexOf('aov-heatmap') !== -1 && enc.strokeOpacity === undefined)
                extra.strokeOpacity = {condition: {test: dimmed, value: 0}};
            u.encoding = Object.assign({}, u.encoding, extra);
        });
        return spec;
    },

    // --- Link groups (`config(link=(; group, key))`) ---
    // Plots and tables showing the same items join a named group. Hovering a
    // linked plot's mark announces its key on `document` as an `htmxo:link`
    // event, detail {group, key, keys, source} (the key as a string, null when
    // the hover ends; `keys` the hovered items' keys, [key] or []; `source` is
    // the plot element), the contract HTMXObjects' tables share. A table's
    // group row (a street of its items) announces all its members' keys, with
    // key null. Every other member of the group shows the keys: a linked plot
    // highlights its marks whose `key` field is one of them, and no keys
    // clears that. An announcement without `keys` shows its `key`. The
    // hovered plot itself is not dimmed.
    _link: function(id) {
        var cur = this._cur[id], link = cur && cur.spec && cur.spec._aov && cur.spec._aov.link;
        return link && link.group ? link : null;
    },
    _announce: function(id, datum) {
        var link = this._link(id);
        if (!link || !datum || !Object.prototype.hasOwnProperty.call(datum, link.key) ||
            datum[link.key] === null || datum[link.key] === undefined) return null;
        var key = this._linkKeyText(link, datum[link.key]);
        this._announceKey(id, key);
        return key;
    },
    // A key value as the group compares it: the text Julia writes the value
    // as, which is what a table keys its rows by (`string(x)`). Vega holds a
    // date or date-time field as epoch milliseconds, so a temporal key
    // (`link.temporal`, set from the key column's type) is written back:
    // a DateTime as its wall-clock time, `2026-03-15T17:00:00`, the way Vega
    // parsed it (local time), and a Date as `2026-03-15`, which Vega parses
    // as UTC midnight. Every other value is its String().
    _linkKeyText: function(link, v) {
        var kind = link && link.temporal;
        if (v instanceof Date) v = +v;
        if (!kind || typeof v !== 'number' || !isFinite(v)) return String(v);
        var d = new Date(v), p = function(n, w) { return String(n).padStart(w || 2, '0'); };
        if (kind === 'date') return d.getUTCFullYear() + '-' + p(d.getUTCMonth() + 1) + '-' + p(d.getUTCDate());
        var s = d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + 'T' +
            p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
        // Julia writes milliseconds without trailing zeros: `…T17:00:00.5`.
        return d.getMilliseconds() ? s + '.' + p(d.getMilliseconds(), 3).replace(/0+$/, '') : s;
    },
    _announceKey: function(id, key) {
        var link = this._link(id);
        if (!link) return;
        document.dispatchEvent(new CustomEvent('htmxo:link',
            {detail: {group: link.group, key: key, keys: key === null ? [] : [key], source: this._els[id] || null}}));
    },
    // The keys an announcement shows, as strings: its `keys` list, or the
    // one `key` of a sender that has no list (none when it is null).
    _linkKeys: function(d) {
        var keys = Array.isArray(d.keys) ? d.keys : [d.key];
        return keys.filter(function(k) { return k !== null && k !== undefined; }).map(String);
    },
    // The latest announcement per group, {keys, source}.
    _linkState: {},
    _showLinkKeys: function(id, link, keys) {
        // A figure whose readout runs along the key (a time series keyed by
        // its time) shows the announced x with its readout: dimming would
        // grey out every line and band, whose one mark spans all x values.
        if (this._readoutOwnsLink(id)) {
            this.clearHighlight(id);
            if (keys.length === 1) this._readoutAtKey(id, keys[0]); else this._readoutHide(id, false);
            if (keys.length < 2) return;
        }
        if (!keys.length) { this.clearHighlight(id); return; }
        var self = this, wanted = new Set(keys);
        // As `AoV.highlight(id, {key: keys})`, comparing the key as the group
        // writes it (_linkKeyText): a row without the key field stays bright.
        this.highlight(id, function(d) {
            if (!d || !Object.prototype.hasOwnProperty.call(d, link.key)) return true;
            return wanted.has(self._linkKeyText(link, d[link.key]));
        });
    },
    _joinLinkState: function(id) {
        var link = this._link(id), st = link && this._linkState[link.group];
        if (st && st.keys.length && st.source !== this._els[id]) this._showLinkKeys(id, link, st.keys);
    },

    // --- A figure and its own data tables ---
    // The "Show data" and "Show summary" tables (showPlotData,
    // renderPrettySummary) show the rows the figure's marks are drawn from,
    // so a row and its marks are linked by hover with nothing to set (user
    // principles `hover-link`, `stack-ux-default`; snag
    // aov-show-data-ta-25e99381). The tables are members of a link group as
    // HTMXObjects' tables are: `data-htmxo-link` names the group,
    // `data-htmxo-link-key` keys a row, and HTMXObjects' table runtime
    // announces a hovered row and lights the rows a member announces. A
    // figure with `config(link=(; group, key))` puts its tables in that group,
    // keyed by that column, so a row lights the group's other members too.
    // Any other figure puts them in a group of its own, `aov:<plot id>`,
    // keyed by the row itself (_tableLink): a hovered row lights the marks
    // drawn from that row (_showDataKeys), and a hovered mark, or the x the
    // readout shows, lights its rows (_dataKeysOf). A mark drawn from a row
    // the browser derived (a bar Vega-Lite counts) goes with the rows that
    // agree with it on every column they share (_sharedMatch).
    _dataGroup: function(id) { return 'aov:' + id; },
    // Per plot, the rows its tables show: key -> {row, table}.
    _dataLinks: {},
    _tableRowKeys: typeof WeakMap === 'function' ? new WeakMap() : null,
    _tableRowSeq: 0,
    _tableSeq: 0,
    // The link of a table of plot `id` whose `rows` were built from the
    // view's rows `sources` (same order), as {group, keys: Map(row -> key)};
    // null when no row has a key.
    _tableLink: function(id, rows, sources) {
        if (!rows || !sources || sources.length !== rows.length) return null;
        var self = this, link = this._link(id), keys = new Map();
        if (link) {
            sources.forEach(function(t, i) {
                var v = t && t[link.key];
                if (v !== null && v !== undefined) keys.set(rows[i], self._linkKeyText(link, v));
            });
            return keys.size ? {group: link.group, keys: keys} : null;
        }
        if (!this._tableRowKeys || typeof Map !== 'function') return null;
        var reg = this._dataLinks[id] || (this._dataLinks[id] = new Map()), table = ++this._tableSeq;
        sources.forEach(function(t, i) {
            if (!t || typeof t !== 'object') return;
            var k = self._tableRowKeys.get(t);
            if (k === undefined) { k = String(++self._tableRowSeq); self._tableRowKeys.set(t, k); }
            reg.set(k, {row: t, table: table});
            keys.set(rows[i], k);
        });
        return keys.size ? {group: this._dataGroup(id), keys: keys} : null;
    },
    // A linked table shows its group's current keys once built (a page turned).
    _linkShown: function(table) {
        if (table.dataset.htmxoLink && typeof window.htmxoLinkApply === 'function') window.htmxoLinkApply(table, false);
    },
    // The keys of the shown rows a mark's row `d` stands for: the row itself,
    // else every shown row that agrees with it on the columns they share.
    // Empty while no table of the figure has been shown.
    _dataKeysOf: function(id, d) {
        var reg = this._dataLinks[id];
        if (!reg || !reg.size || !d || typeof d !== 'object') return [];
        var k = this._tableRowKeys.get(d);
        if (k !== undefined && reg.has(k)) return [k];
        var self = this, keys = [];
        reg.forEach(function(e, key) { if (self._sharedMatch(d, e.row) === true) keys.push(key); });
        return keys;
    },
    // Whether rows `a` and `b` hold the same values in every column both
    // have: true, false, or null when they share none. Only plain values
    // compare (a time as its milliseconds); the merged layers' `__src` and
    // the runtime's `__aov…` columns do not.
    _sharedMatch: function(a, b) {
        var any = false, has = Object.prototype.hasOwnProperty;
        for (var f in a) {
            if (!has.call(a, f) || !has.call(b, f) || f === '__src' || f.indexOf('__aov') === 0) continue;
            var x = a[f], y = b[f];
            if (x instanceof Date) x = +x;
            if (y instanceof Date) y = +y;
            if ((x !== null && typeof x === 'object') || (y !== null && typeof y === 'object')) continue;
            any = true;
            if (x !== y && (x === null || x === undefined || y === null || y === undefined || String(x) !== String(y)))
                return false;
        }
        return any ? true : null;
    },
    // Announce the figure's own rows `keys` (none: the hover ended).
    _announceData: function(id, keys) {
        document.dispatchEvent(new CustomEvent('htmxo:link', {detail: {group: this._dataGroup(id),
            key: keys.length === 1 ? keys[0] : null, keys: keys, source: this._els[id] || null}}));
        return keys.length ? keys : null;
    },
    // A figure with a readout shows a hovered table row at the row's x, as
    // it does for a link keyed by its x (_showLinkKeys), and announces the
    // rows at the x it shows.
    _readoutOwnsData: function(id) {
        var st = this._readouts[id];
        return !this._link(id) && !!(st && st.plan);
    },
    // The x key (_readoutAtKey) of shown row `t`, or null when the readout
    // does not run along a column the row has.
    _readoutDataKey: function(id, t) {
        var st = this._readouts[id];
        if (!st || !st.plan || !t) return null;
        var fields = (st.plan.xFields && st.plan.xFields.length) ? st.plan.xFields : [st.plan.x];
        for (var i = 0; i < fields.length; i++) {
            var v = t[fields[i]];
            if (fields[i] && v !== null && v !== undefined) return this._linkKeyText(null, v);
        }
        return null;
    },
    // Show the figure's rows `keys`, which a table row announced: the marks
    // drawn from those rows stay bright and the rest of their table's marks
    // dim, as a link group's keys do; marks of rows no table shows go with
    // the rows by the columns they share, and stay bright when they share
    // none. With a readout, one row shows the readout at its x instead.
    _showDataKeys: function(id, keys) {
        var reg = this._dataLinks[id], shown = [];
        if (reg) keys.forEach(function(k) { var e = reg.get(k); if (e) shown.push(e); });
        if (this._readoutOwnsData(id)) {
            var x = shown.length === 1 ? this._readoutDataKey(id, shown[0].row) : null;
            if (x !== null) { this.clearHighlight(id); this._readoutAtKey(id, x, {}); return; }
            this._readoutHide(id, false);
        }
        if (!shown.length) { this.clearHighlight(id); return; }
        var self = this, wanted = new Set(keys), tables = new Set(shown.map(function(e) { return e.table; }));
        this.highlight(id, function(d) {
            if (!d || typeof d !== 'object') return true;
            var k = self._tableRowKeys.get(d), e = k === undefined ? null : reg.get(k);
            if (e) return tables.has(e.table) ? wanted.has(k) : true;
            var match = null;
            for (var i = 0; i < shown.length; i++) {
                var m = self._sharedMatch(d, shown[i].row);
                if (m) return true;
                if (m === false) match = false;
            }
            return match === null;
        });
    },
    // --- Rows a page computes in the browser ---
    // An HTMXObjects `semantic_app` page that computes a property in the
    // browser raises `htmxo:bound-columns` on each element showing rows of it
    // (`bound(p; columns)`), with the new columns. `to_node` marks a plot drawn
    // from such rows on its `.aov-plot-area`, the element that holds the plot
    // and its embed script (so a static export reads the embedded rows as
    // bound): `data-aov-bound-for` names the plot, the marker its dataset. The
    // columns replace that dataset, as `updateData` does.
    _watchBound: function() {
        if (this._boundListener) return;
        var self = this;
        this._boundListener = function(e) {
            var area = e.target, id = area && area.getAttribute && area.getAttribute('data-aov-bound-for');
            if (!id) return;
            var marker = JSON.parse(area.getAttribute('data-htmxo-bound-columns') || '{}'), d = e.detail || {};
            self.updateData(id, {n: d.n, columns: d.columns}, marker.dataset);
        };
        document.addEventListener('htmxo:bound-columns', this._boundListener);
    },
    _watchLinks: function() {
        if (this._linkListener) return;
        var self = this;
        this._linkListener = function(e) {
            var d = e.detail || {};
            if (typeof d.group !== 'string') return;
            var keys = self._linkKeys(d);
            self._linkState[d.group] = {keys: keys, source: d.source || null};
            Object.keys(self._cur).forEach(function(id) {
                if (d.source && d.source === self._els[id]) return;
                var link = self._link(id);
                if (link) { if (link.group === d.group) self._showLinkKeys(id, link, keys); }
                else if (d.group === self._dataGroup(id)) self._showDataKeys(id, keys);
            });
        };
        document.addEventListener('htmxo:link', this._linkListener);
    },

    // --- Click selections (`config(link=(; …, on=:click))`, `config(select=(; field, group, initial))`) ---
    // A click or long press on a mark of a plot whose link has `on: 'click'`
    // selects that mark's key for its group: the selection replaces the
    // group's keys, Shift-click adds or removes one, and a click on blank
    // space leaves them (snag `click-a-map-key-a85f71a9`, design `0n1b5vy`).
    // The runtime keeps one selection per group, `_selections[group] =
    // {keys, source}`, and announces each change on `document` as
    // `aov:select`, detail {group, keys, source}. A plot that follows the
    // group (`_aov.select`) draws only the rows whose field is one of the keys:
    // its `aov_select` parameter, which the lowering's filter reads, is set
    // on the live view, so a selection is no re-embed, and its datasets read
    // from a per-key address (`_aov.select.keyed`) get the selected keys'
    // rows, fetched once per address. The clicked plot outlines its selected
    // marks (`aov_selected`, `_withSelected`). A group starts at the keys the
    // page address names (`?<group>=<key>`), else at the first follower's
    // `initial`, and each change is written back to the address unless a
    // clicked plot of the group says `address: false`.
    _selections: {},
    _keyedRows: {},
    // Per plot: the keys whose rows each per-key dataset holds, by dataset
    // (none recorded: the embedded `initial` rows).
    _keyedShown: {},
    _selectRev: 0,
    _SELECTED_PARAM: 'aov_selected',
    _follow: function(id) {
        var cur = this._cur[id], f = cur && cur.spec && cur.spec._aov && cur.spec._aov.select;
        return f && f.group ? f : null;
    },
    _clickLink: function(id) {
        var link = this._link(id);
        return link && link.on === 'click' ? link : null;
    },
    // Public: the keys a group has selected, as strings ([] for none).
    selected: function(group) {
        var st = this._selections[group];
        return st ? st.keys.slice() : [];
    },
    // Public: select `keys` (an array of keys, [] for none) for `group`, as a
    // click on a mark of the group does. `source` is the element that chose
    // them (null from page script).
    select: function(group, keys, source) {
        var self = this, seen = {};
        keys = [].concat(keys === null || keys === undefined ? [] : keys)
            .filter(function(k) { return k !== null && k !== undefined; }).map(String)
            .filter(function(k) { return seen[k] ? false : (seen[k] = true); });
        self._selections[group] = {keys: keys, source: source || null};
        self._selectRev++;
        self._writeAddress(group, keys);
        Object.keys(self._cur).forEach(function(id) {
            var f = self._follow(id), link = self._clickLink(id);
            if (f && f.group === group) self._showSelect(id);
            if (link && link.group === group) self._showSelected(id);
        });
        document.dispatchEvent(new CustomEvent('aov:select',
            {detail: {group: group, keys: keys.slice(), source: source || null}}));
    },
    _clickSelect: function(id, datum, event) {
        var link = this._clickLink(id);
        if (!link || !datum || !Object.prototype.hasOwnProperty.call(datum, link.key) ||
            datum[link.key] === null || datum[link.key] === undefined) return;
        var key = this._linkKeyText(link, datum[link.key]), keys = this.selected(link.group);
        if (event && event.shiftKey)
            keys = keys.indexOf(key) === -1 ? keys.concat([key]) : keys.filter(function(k) { return k !== key; });
        else keys = [key];
        this.select(link.group, keys, this._els[id] || null);
    },
    // A group's first selection: the keys the page address names, else
    // `initial` (a follower's; a clicked plot passes null, so a map embedded
    // before its followers does not decide that nothing is selected).
    // Recorded quietly, with no `aov:select`: nothing changed yet; a clicked
    // plot already on the page outlines the keys.
    _seedSelection: function(group, initial) {
        if (this._selections[group]) return;
        var named = this._addressKeys(group);
        if (named === null && (initial === null || initial === undefined)) return;
        var self = this;
        self._selections[group] = {keys: named !== null ? named : initial.map(String), source: null};
        self._selectRev++;
        Object.keys(self._cur).forEach(function(id) {
            var link = self._clickLink(id);
            if (link && link.group === group) self._showSelected(id);
        });
    },
    _addressKeys: function(group) {
        try {
            var params = new URLSearchParams(window.location.search);
            return params.has(group) ? params.getAll(group).filter(function(k) { return k !== ''; }) : null;
        } catch (e) { return null; }
    },
    _addressOn: function(group) {
        var self = this;
        return !Object.keys(self._cur).some(function(id) {
            var link = self._clickLink(id);
            return link && link.group === group && link.address === false;
        });
    },
    // The selection in the page address, as `?<group>=<key>` (one parameter
    // per key), keeping the address's other parameters and its hash.
    _writeAddress: function(group, keys) {
        if (!this._addressOn(group)) return;
        try {
            var url = new URL(window.location.href);
            url.searchParams.delete(group);
            keys.forEach(function(k) { url.searchParams.append(group, k); });
            if (url.href !== window.location.href) history.replaceState(history.state, '', url.href);
        } catch (e) { /* a sandboxed frame or a page with no history: the selection stays on the page */ }
    },
    // The spec a following plot embeds, with `aov_select` set to the group's
    // keys (the lowering seeds it with `initial`).
    _withSelect: function(id, spec) {
        var f = spec._aov && spec._aov.select;
        if (!f || !f.group) return spec;
        this._seedSelection(f.group, f.initial || []);
        var keys = this.selected(f.group), name = f.param || 'aov_select';
        (spec.params || []).forEach(function(p) { if (p && p.name === name) p.value = keys.slice(); });
        return spec;
    },
    // The selection on a following plot's live view: the parameter, the rows
    // of a per-key address, the hint, and the layout and data panes after.
    _showSelect: function(id) {
        var self = this, f = self._follow(id);
        if (!f) return;
        var keys = self.selected(f.group);
        self.whenReady(id, function(view) {
            if (self._follow(id) !== f) return;
            try { view.signal(f.param || 'aov_select', keys.slice()); } catch (e) {
                self._console.error.call(console, '[' + id + '] AoV.select:', e);
                return;
            }
            self._selectHint(id, keys);
            if (!self._syncKeyed(id, view, keys)) {
                self._runRelayout(view);
                self._dataChanged(id);
            }
        });
    },
    // After every embed of a plot: a follower shows the group's keys (the
    // embed carried them, but a per-key address's rows may still have to
    // come), and a clicked plot's outline reads the current selection.
    _selectEmbedded: function(id, view) {
        var f = this._follow(id);
        if (f) {
            this._selectHint(id, this.selected(f.group));
            this._syncKeyed(id, view, this.selected(f.group));
        }
    },
    // Swap the selected keys' rows into each dataset a per-key address
    // fills (`_aov.select.keyed`), unless it shows them already. Returns
    // whether rows are on their way (they then relayout when they land).
    _syncKeyed: function(id, view, keys) {
        var self = this, f = self._follow(id), keyed = (f && f.keyed) || [];
        if (!keyed.length) return false;
        var want = keys.join('\n'), shown = self._keyedShown[id] = self._keyedShown[id] || {};
        var initial = (f.initial || []).join('\n');
        var todo = keyed.filter(function(e) {
            return (Object.prototype.hasOwnProperty.call(shown, e.dataset) ? shown[e.dataset] : initial) !== want;
        });
        if (!todo.length) return false;
        Promise.all(todo.map(function(e) { return self._keyedFetch(e.url, f.field, keys); })).then(function(lists) {
            // A newer selection, or a newer spec for the plot, took over.
            if (self.selected(f.group).join('\n') !== want || self._follow(id) !== f) return;
            self.whenReady(id, function(v) {
                if (self._follow(id) !== f) return;
                var vg = self._results[id] && self._results[id].vgSpec;
                todo.forEach(function(e, i) {
                    var d = vg && (vg.data || []).filter(function(x) { return x.name === e.dataset; })[0];
                    var rows = d && d.format ? vega.read(lists[i], d.format) : lists[i];
                    (self._keyedShown[id] = self._keyedShown[id] || {})[e.dataset] = want;
                    self._applyRows(id, v, e.dataset, rows, null);
                });
            });
        }).catch(function(err) {
            self._console.error.call(console, '[' + id + '] AoV.select: the rows of ' + JSON.stringify(keys) + ' could not be loaded:', err);
            // Draw what the selection leaves of the rows it has, rather than
            // the previous selection.
            self.whenReady(id, function(v) { self._runRelayout(v); self._dataChanged(id); });
        });
        return true;
    },
    // The rows of `keys` from the address template `url` (each key in place
    // of `{field}`), one fetch per address and page; a saved card's preload
    // answers first.
    _keyedFetch: function(url, field, keys) {
        var self = this;
        return Promise.all(keys.map(function(k) {
            var address = url.split('{' + field + '}').join(encodeURIComponent(k));
            if (!self._keyedRows[address]) {
                var text = Object.prototype.hasOwnProperty.call(self._preloaded, address) ?
                    Promise.resolve(self._preloaded[address]) :
                    fetch(address).then(function(r) {
                        if (!r.ok) throw new Error(address + ' answered HTTP ' + r.status);
                        return r.text();
                    });
                self._keyedRows[address] = text.then(function(t) { return JSON.parse(t); });
                self._keyedRows[address].catch(function() { delete self._keyedRows[address]; });
            }
            return self._keyedRows[address];
        })).then(function(lists) { return [].concat.apply([], lists); });
    },
    // A following plot with nothing selected says what a click does, in a
    // line above its (empty) plot area.
    _selectHint: function(id, keys) {
        var el = this._els[id];
        if (!el || !el.parentNode) return;
        var host = el.parentNode, hint = host.querySelector(':scope > .aov-select-hint[data-aov-hint-for="' + id + '"]');
        if (keys.length) { if (hint) hint.remove(); return; }
        if (!hint) {
            hint = document.createElement('p');
            hint.className = 'aov-select-hint';
            hint.setAttribute('data-aov-hint-for', id);
            hint.setAttribute('role', 'status');
            hint.style.cssText = 'margin:0 0 .25em;font-size:.85em;opacity:.75';
            host.insertBefore(hint, el);
        }
        hint.textContent = this._texts(el)('select_hint');
    },
    // Whether a following plot draws row `r` while `keys` are selected: the
    // lowering's filter (`_apply_select_group!`, src/link.jl), which keeps
    // a row with no valid key and a row whose key's text, as Vega's
    // `toString` writes it, is one of the keys.
    _selectKeep: function(field, keys) {
        var want = new Set([].concat(keys || []).map(String));
        return function(r) {
            var v = r ? r[field] : undefined;
            if (v === null || v === undefined || v !== v) return true;
            return v !== '' && want.has(String(v));
        };
    },
    // The rows a plot's live view lets through its selection filter, by the
    // keys that view filters with; null for a plot that follows none.
    _selectKeptBy: function(id, view) {
        var f = this._follow(id);
        return f ? this._selectKeep(f.field, view.signal(f.param || 'aov_select')) : null;
    },
    // Rows a following plot's downloads and data panes give: those it draws.
    _selectFiltered: function(id, rows) {
        var f = this._follow(id);
        if (!f || !rows) return rows;
        return rows.filter(this._selectKeep(f.field, this.selected(f.group)));
    },
    // The outline a clicked plot draws around its selected marks: a 2 px
    // stroke in the page's text colour (3 px on lines), the selected marks
    // painted last. Patches the copy the view embeds, as _withHighlight does.
    _selectedValue: function(link) {
        return {group: link.group, key: link.key, temporal: link.temporal || null, rev: this._selectRev};
    },
    _registerSelected: function() {
        if (this._selectedRegistered || typeof vega === 'undefined' || !vega.expressionFunction) return;
        var self = this;
        vega.expressionFunction('aovSelected', function(s, datum) {
            var st = s && self._selections[s.group];
            if (!st || !st.keys.length || !datum || !Object.prototype.hasOwnProperty.call(datum, s.key)) return false;
            var v = datum[s.key];
            return v !== null && v !== undefined && st.keys.indexOf(self._linkKeyText(s, v)) !== -1;
        });
        this._selectedRegistered = true;
    },
    _withSelected: function(id, spec) {
        var link = spec._aov && spec._aov.link;
        if (!link || link.on !== 'click' || !link.group) return spec;
        var self = this, name = self._SELECTED_PARAM;
        self._registerSelected();
        self._seedSelection(link.group, null);
        spec.params = (spec.params || []).filter(function(p) { return p.name !== name; })
            .concat([{name: name, value: self._selectedValue(link)}]);
        var test = name + ' !== null && aovSelected(' + name + ', datum)';
        var el = self._elOf(id), ink = (el && self._themeOn(spec) && getComputedStyle(el).color) || '#333';
        self._legendUnits(spec).forEach(function(info) {
            var u = info.unit, enc = info.encoding;
            var mark = self._markType(u);
            var style = typeof u.mark === 'object' ? [].concat(u.mark.style || []) : [];
            if (style.indexOf('aov-passive') !== -1 || mark === 'text' || self._compositeUnit(u)) return;
            var path = ['line', 'area', 'trail', 'rule'].indexOf(mark) !== -1, extra = {};
            // Drawn last, so no neighbour paints over the outline. Vega-Lite
            // sorts bars' stacks and paths' points by `order`, so only marks
            // that stand alone take it.
            if (['geoshape', 'rect', 'point', 'circle', 'square'].indexOf(mark) !== -1 && enc.order === undefined)
                extra.order = {condition: {test: test, value: 1}, value: 0};
            if (!path) {
                var st = enc.stroke;
                if (st === undefined) extra.stroke = {condition: {test: test, value: ink}};
                else if (st && typeof st === 'object' && st.condition === undefined) extra.stroke = Object.assign({}, st, {condition: {test: test, value: ink}});
            }
            var sw = enc.strokeWidth, width = path ? 3 : 2;
            if (sw === undefined) extra.strokeWidth = {condition: {test: test, value: width}};
            else if (sw && typeof sw.value === 'number' && sw.condition === undefined && sw.field === undefined)
                extra.strokeWidth = {condition: {test: test, value: Math.max(width, sw.value)}, value: sw.value};
            if (Object.keys(extra).length) u.encoding = Object.assign({}, u.encoding, extra);
        });
        return spec;
    },
    _showSelected: function(id) {
        var self = this, link = self._clickLink(id);
        if (!link) return;
        self.whenReady(id, function(view) {
            try { view.signal(self._SELECTED_PARAM, self._selectedValue(link)).runAsync(); } catch (e) { /* embedded without the outline */ }
        });
    },

    // --- Labels of reference lines and periods (src/ref_labels.jl) ---
    // `mapping(:t; text=:name) * visual(VLines)` (and VSpan) labels stand
    // just above the plot area, at their line; labels close together go into
    // rows so they never overprint, as AP4 stacks them. After every draw that
    // can move them (the embed, a resize, a data change, a zoom), each
    // panel's labels are measured as drawn and, from left to right, each
    // takes the first row where it clears the label before it; a label whose
    // line is out of view (zoomed away) is hidden (row -1). The rows reach
    // the labels through the `aov_ref_rows` parameter; they are set only
    // when they change, so the redraw that follows settles.
    // `visual(VLines; text_position=:inside)` labels (`__aov_ref_inside`)
    // stand inside the plot area, 4 px right of their line, with rows
    // stepping down; they are packed apart from the labels above the plot.
    // One that would run past the plot's right edge stands left of its line
    // instead (`aov_ref_left`), unless there is even less room on the left;
    // a line on the right edge itself is still in view and keeps its label.
    _REF_ROWS: 'aov_ref_rows',
    _REF_LEFT: 'aov_ref_left',
    _REF_GAP: 6,
    _REF_INSIDE_DX: 4,
    _refPending: {},
    _refLabelsWatch: function(id, view) {
        var self = this;
        try { view.signal(self._REF_ROWS); } catch (err) { return; }
        view.addResizeListener(function() { if (self.views[id] === view) self._refLabelsSoon(id); });
        // A zoom moves the lines: AoV's zoom parameter `grid` drives one
        // signal per zoomed field (`grid_<field>`), so follow all of them;
        // facet cells that zoom their own axes change `aov_cell_zoom`.
        var names = ['width', 'height'];
        try {
            Object.keys(view.getState({signals: vega.truthy, data: vega.falsy}).signals || {}).forEach(function(n) {
                if (/^grid(_|$)/.test(n) || n === self._LEGEND_ZOOM || n === self._CELL_ZOOM) names.push(n);
            });
        } catch (err) { /* no state: size changes only */ }
        names.forEach(function(name) {
            try { view.addSignalListener(name, function() { if (self.views[id] === view) self._refLabelsSoon(id); }); }
            catch (err) { /* no such signal: nothing to follow */ }
        });
        self._refLabelsSoon(id);
    },
    _refLabelsSoon: function(id) {
        var self = this;
        if (self._refPending[id]) return;
        self._refPending[id] = setTimeout(function() { delete self._refPending[id]; self._layoutRefLabels(id); }, 0);
    },
    _layoutRefLabels: function(id) {
        var self = this, view = self.views[id];
        if (!view) return;
        var current;
        try { current = view.signal(self._REF_ROWS); } catch (err) { return; }
        var panels = new Map();
        (function walk(item) {
            if (item.mark && item.mark.marktype === 'text' && item.datum && item.datum.__aov_ref_key !== undefined) {
                var g = item.mark.group;
                if (!panels.has(g)) panels.set(g, []);
                panels.get(g).push(item);
            }
            (item.items || []).forEach(walk);
        })(view.scenegraph().root);
        if (!panels.size) return;
        var currentLeft = null;
        try { currentLeft = view.signal(self._REF_LEFT); } catch (err) { /* no inside labels */ }
        var rows = {}, left = {}, dx = self._REF_INSIDE_DX;
        panels.forEach(function(items, g) {
            var width = g && typeof g.width === 'number' ? g.width : view.width();
            // Each label's extent as it is to stand: above the plot as drawn;
            // inside it from its line and measured width, so a label that
            // changes side is packed where it goes, not where it was drawn.
            var placed = [[], []];
            items.forEach(function(it) {
                var key = it.datum.__aov_ref_key, b = it.bounds, inside = it.datum.__aov_ref_inside === true;
                // In view: its line inside the plot. One on the right edge has
                // no room above the plot, but an inside label stands left of it.
                if (!(it.x >= -0.5 && (inside ? it.x <= width + 0.5 : it.x < width - 0.5))) {
                    if (!(key in rows)) rows[key] = -1;
                    return;
                }
                var x1 = b.x1, x2 = b.x2;
                if (inside) {
                    var w = b.x2 - b.x1;
                    var toLeft = it.x + dx + w > width && it.x - dx - w >= -(it.x + dx + w - width);
                    if (toLeft) left[key] = true;
                    x1 = toLeft ? it.x - dx - w : it.x + dx;
                    x2 = x1 + w;
                }
                placed[inside ? 1 : 0].push({key: key, x1: x1, x2: x2});
            });
            placed.forEach(function(labels) {
                var ends = [];
                labels.sort(function(a, b) { return a.x1 - b.x1; }).forEach(function(l) {
                    var r = 0;
                    while (r < ends.length && l.x1 < ends[r] + self._REF_GAP) r++;
                    ends[r] = l.x2;
                    rows[l.key] = Math.max(rows[l.key] === undefined ? -1 : rows[l.key], r);
                });
            });
        });
        var same = JSON.stringify(rows) === JSON.stringify(current || {});
        var sameLeft = currentLeft === null || JSON.stringify(left) === JSON.stringify(currentLeft || {});
        if (same && sameLeft) return;
        if (!same) view.signal(self._REF_ROWS, rows);
        if (!sameLeft) view.signal(self._REF_LEFT, left);
        view.resize().runAsync().catch(function(err) { self._console.error.call(console, '[' + id + ']', err); });
    },

    // --- Readout: every series' value at the pointer's x ---
    // A figure with a line or area layer on a continuous x (a time series, a
    // ribbon, a curve over a sample size), and a ribbon's point-interval
    // drawing, get a readout; `config(readout=false)` turns it off and
    // `config(readout=true)` gives one to any figure with a continuous x.
    // While the pointer is over a plot area, a rule marks the nearest x that
    // has data and one box lists every series there:
    // - a series with an interval (a ribbon's or band's widest, the rules of
    //   its interval drawing) as its median with that interval,
    //   `142 (138–148)`, all three rounded at the second significant digit of
    //   the interval's width;
    // - a line or a single point as its value, to four significant digits;
    // - a binned histogram bar (`histogram()`, unfaceted, wrapped or faceted)
    //   as its bin range and count across the bin's x-span, listing each
    //   category in a coloured stack and bolding a directly hovered bar first;
    // - a cloud of points at one x (single runs) is left out except for
    //   the point under the pointer, shown first in its panel.
    // A layer drawn with `visual(...; inspectable=false)` (marks styled
    // `aov-passive`) is left out, as Makie's DataInspector skips such a
    // plot: a `Band` from 0 to a line's value is a wash under that line, not
    // its interval, and a figure whose only line is passive gets no readout
    // unless `config(readout=true)`.
    // Series are named by their colour field's value, by the layer's
    // `visual(...; label=…)` (`_aov_label`) or constant colour's legend
    // entry (`color.datum`), or by its y title (the axis's, else the
    // encoding's). Value layers of one name that plot different columns are
    // a row each, and an interval goes with the value layer drawn next after
    // it (_readoutEntries). In a faceted figure the readout follows the panel under the
    // pointer. A `vconcat` stack's box lists every panel's series, each
    // panel's under its y title (_readoutStackPlan). The box stands in for
    // the mark tooltip while it shows. When
    // the figure's link key is its x field, the readout's x is announced to
    // the link group, and another member's announcement of one x (a table
    // row) shows the rule and box there (_showLinkKeys).
    // It needs no mouse: a finger slides it sideways or taps it open
    // (_attachTouch), and the plot is a tab stop whose arrow keys step it from
    // x to x (_readoutKey).
    // The plan is read from the spec as embedded, the values from the
    // scenegraph, so picker remaps, data updates and drawings switches are
    // read as drawn. Listeners on the element look the view up by id (R3).
    _readouts: {},
    _READOUT_PATHS: {line: 1, area: 1, trail: 1},
    _READOUT_MARKS: {line: 1, area: 1, trail: 1, point: 1, circle: 1, square: 1, tick: 1, bar: 1, rule: 1},
    // The units a readout reads, by the scenegraph name of their marks:
    // mark type, x field (a ribbon interval drawing's own x, not its dodged
    // one), y and y2 fields, colour field, y title, and any x-bin specification
    // for histograms. Null when the figure gets no readout.
    _readoutPlan: function(spec, namePrefix) {
        var aov = (spec && spec._aov) || {};
        if (!spec || aov.readout === false || spec.hconcat || spec.repeat) return null;
        if (spec.concat) return namePrefix === undefined && this._isPanelWrap(spec) ? this._readoutStackPlan(spec, aov) : null;
        if (spec.vconcat) return namePrefix === undefined ? this._readoutStackPlan(spec, aov) : null;
        var inner = spec.spec || spec, top = inner.encoding || {};
        var faceted = !!(spec.facet || spec.spec || top.column || top.row || top.facet);
        var layered = Array.isArray(inner.layer), units = layered ? inner.layer : [inner];
        var prefix = (namePrefix || '') + (faceted ? 'child_' : ''), dodge = aov.dodgeX;
        var indepX = !!((spec.resolve && spec.resolve.scale && spec.resolve.scale.x === 'independent') ||
            (inner.resolve && inner.resolve.scale && inner.resolve.scale.x === 'independent'));
        var plan = {units: {}, order: [], x: null, xFields: [], xType: null, xTitle: null, xTitled: false,
            faceted: faceted, series: null, panel: this._panelLabelsOf(spec)};
        var paths = false, config = spec.config || {}, passiveTitles = {};
        units.forEach(function(u, i) {
            if (!u || u.layer) return;
            var enc = layered ? Object.assign({}, top, u.encoding || {}) : (u.encoding || {});
            var markDef = typeof u.mark === 'string' ? {type: u.mark} : (u.mark || {});
            var mark = markDef.type;
            var x = enc.x, y = enc.y;
            var yCount = !!(y && !y.field && y.aggregate === 'count');
            if (!this._READOUT_MARKS[mark] || !x || !x.field || !y || !(y.field || yCount) || y.bin) return;
            if (x.type !== 'quantitative' && x.type !== 'temporal') return;
            // Bars on a continuous x are placed by edges AoV computes
            // (`_bar_edges!`, src/layer_to_vl.jl): their x is their own column.
            // Binned histograms keep their bin edges so they match continuous x
            // layers across the bin interval rather than only at one x value.
            var edges = u._aov_edges && u._aov_edges.channel === 'x' && x.field === u._aov_edges.lo ? u._aov_edges : null;
            var bin = edges ? null : this._readoutBin(u, inner, spec, x, enc.x2);
            var xf = edges ? edges.field : bin ? bin.source :
                dodge && x.field === dodge.as ? dodge.field : this._fieldName(x.field);
            var xt = this._readoutTitleText(x.axis && x.axis.title) || this._readoutTitleText(x.title);
            if (this._isPassiveStyle(markDef.style)) {
                if (xt && !passiveTitles[xf]) passiveTitles[xf] = xt;
                return;
            }
            if (plan.x === null) {
                plan.x = xf; plan.xType = x.type; plan.xTitle = xt || xf; plan.xTitled = !!xt;
            } else {
                if (x.type !== plan.xType) return;
                if (indepX && xf !== plan.x) return;
                if (xt && !plan.xTitled) { plan.xTitle = xt; plan.xTitled = true; }
            }
            if (plan.xFields.indexOf(xf) < 0) plan.xFields.push(xf);
            if (this._READOUT_PATHS[mark]) paths = true;
            var color = enc.color && this._fieldName(enc.color.field);
            if (color && plan.series === null) plan.series = color;
            var tip = [].concat(enc.tooltip || []).filter(function(t) {
                return t && (y.field ? t.field === y.field : (yCount && t.aggregate === 'count' && !t.field));
            })[0];
            var tipTitle = tip ? this._readoutTitleText(tip.title) : null;
            var yf = yCount ? '__count' : (y.aggregate ? y.aggregate + '_' + this._fieldName(y.field) : this._fieldName(y.field));
            // A unit with a point overlay (or an area with a line overlay)
            // is drawn as a layer of its own, the mark itself first.
            var base = prefix + (layered ? 'layer_' + i + '_' : '');
            var name = base + (this._readoutOverlaid(markDef, enc, config) ? 'layer_0_marks' : 'marks');
            plan.units[name] = {mark: mark, x: xf, edges: edges, bin: bin, y: yf, y2: enc.y2 && this._fieldName(enc.y2.field), color: color,
                title: this._readoutTitleText(y.axis && y.axis.title) || this._readoutTitleText(y.title) || tipTitle ||
                    (yCount ? 'Count of Records' : this._fieldName(y.field)),
                tip: tipTitle, label: typeof u._aov_label === 'string' ? u._aov_label : this._readoutDatumName(color ? {} : enc),
                index: plan.order.length};
            plan.order.push(name);
        }, this);
        if (!plan.xTitled && plan.x !== null) {
            for (var pi = 0; pi < plan.xFields.length; pi++) {
                var pt = passiveTitles[plan.xFields[pi]];
                if (pt) { plan.xTitle = pt; plan.xTitled = true; break; }
            }
        }
        if (!plan.order.length || !(paths || dodge || aov.readout === true)) return null;
        plan.paths = paths;
        return plan;
    },
    // Describe a binned x encoding so `_readoutItems` can recover `[lo, hi]`
    // from either Vega-Lite's generated `bin_*` fields (unfaceted/wrapped
    // histograms) or explicit `x`/`x2` edge fields (faceted `col=`/`row=`
    // histograms, mapping `__bin_lo__` back to the `bin` transform's source).
    _readoutBin: function(u, inner, spec, x, x2) {
        if (!x || !x.bin || x.bin === false) return null;
        if (x.bin === 'binned') {
            if (!x2 || !x2.field) return null;
            var lo = this._fieldName(x.field), hi = this._fieldName(x2.field), src = lo;
            var ts = [].concat(u.transform || [], inner !== u ? (inner.transform || []) : [],
                spec !== inner && spec !== u ? (spec.transform || []) : []);
            for (var i = 0; i < ts.length; i++) {
                var t = ts[i];
                if (!t || !t.bin || !t.field) continue;
                var as = Array.isArray(t.as) ? t.as[0] : t.as;
                if (as === x.field || this._fieldName(as) === lo) { src = this._fieldName(t.field); break; }
            }
            return {mode: 'edges', lo: lo, hi: hi, source: src};
        }
        var f = this._fieldName(x.field);
        return {mode: 'vl', field: f, source: f};
    },
    // Recover `[lo, hi]` for a binned histogram item's datum.
    _readoutBinBounds: function(d, bin) {
        if (!d || !bin) return null;
        var lo, hi;
        if (bin.mode === 'edges') {
            lo = d[bin.lo]; hi = d[bin.hi];
        } else {
            var keys = Object.keys(d), found = null, suffix = '_' + bin.field, safe = '_' + bin.field.replace(/\W+/g, '_');
            for (var i = 0; i < keys.length; i++) {
                var k = keys[i];
                if (k.indexOf('bin_') !== 0 || !Object.prototype.hasOwnProperty.call(d, k + '_end')) continue;
                if (found === null) found = k;
                if (k.slice(-suffix.length) === suffix || k.slice(-safe.length) === safe) { found = k; break; }
            }
            if (!found) return null;
            lo = d[found]; hi = d[found + '_end'];
        }
        if (lo instanceof Date) lo = +lo;
        if (hi instanceof Date) hi = +hi;
        if (typeof lo !== 'number' || !isFinite(lo) || typeof hi !== 'number' || !isFinite(hi)) return null;
        return lo <= hi ? [lo, hi] : [hi, lo];
    },
    // Vega-Lite draws a line, rule, trail or area with a point overlay
    // (`mark.point`, else `config.<mark>.point` or a `shape` encoding), and an
    // area with a line overlay (`mark.line`, else `config.area.line`), as a
    // layer: the mark itself is then named `…layer_0_marks`, the overlays
    // after it (its path-overlay normalizer). `visual(ScatterLines)` is such
    // a line (`point: true`), and so is a hand-written line with points.
    _readoutOverlaid: function(markDef, enc, config) {
        var type = markDef.type, cfg = config[type] || {};
        if (!{line: 1, rule: 1, trail: 1, area: 1}[type]) return false;
        var point = markDef.point === 'transparent' || !!markDef.point ||
            (markDef.point === undefined && !!(cfg.point || enc.shape));
        var line = type === 'area' && (!!markDef.line || (markDef.line === undefined && !!cfg.line));
        return point || line;
    },
    // A title as text: Vega-Lite writes a multi-line one as an array.
    _readoutTitleText: function(t) {
        if (Array.isArray(t)) t = t.join(' ');
        // A tooltip row's title, without the marks that tell it apart
        // from an earlier row of the same title (_distinctTooltips).
        t = this._plainTooltipTitle(t);
        return typeof t === 'string' && t ? t : null;
    },
    // A unit coloured by a constant (`"color": {"datum": "Observed"}`, or
    // `fill`/`stroke`) is one entry of the colour legend, and that entry
    // names its series, as a `label=` does.
    _readoutDatumName: function(enc) {
        var chans = ['color', 'fill', 'stroke'];
        for (var i = 0; i < chans.length; i++) {
            var e = enc[chans[i]];
            if (e && !e.field && (typeof e.datum === 'string' || typeof e.datum === 'number')) return String(e.datum);
        }
        return null;
    },
    // A `vconcat` stack (src/vconcat.jl) reads as one figure: every panel's
    // units (Vega-Lite names a panel's marks `concat_<k>_…`), the panels as
    // its scopes, one rule through all of them and one box listing every
    // panel's series at the x under the pointer. A panel with
    // `config(readout=false)` is left out (`_aov.panels`). Each unit keeps
    // its panel `k` and that panel's own colour field: panels show different
    // quantities, so a name in two panels is two series (_readoutEntries),
    // listed under each panel's y title (`panelTitles`, _readoutShow).
    // A per-panel-Y wrap (`concat`, `_per_wrap_y_concat!`) is planned the
    // same way, but its panels sit side by side in rows, so its readout
    // follows the hovered panel as a wrap facet's does (`wrapped`): one rule
    // through that panel and its series only, without a panel heading (its
    // title above the panel names it). So does a stack whose panels keep
    // their own x (`vconcat(…; linkxaxes=:none)`, a row stack of
    // `linkxaxes=:none`): one x under the pointer means nothing in the
    // other panels.
    _readoutStackPlan: function(spec, aov) {
        var ownX = !!(spec.resolve && spec.resolve.scale && spec.resolve.scale.x === 'independent');
        var self = this, panels = aov.panels || [], paths = false, wrapped = !!spec.concat || ownX;
        var plan = {units: {}, order: [], x: null, xFields: [], xType: null, xTitle: null, xTitled: false,
            faceted: false, stacked: !wrapped, wrapped: wrapped, series: null, panelTitles: {}};
        (spec.concat || spec.vconcat).forEach(function(child, k) {
            if ((panels[k] || {}).readout === false) return;
            var sub = self._readoutPlan(Object.assign({}, child, {_aov: {readout: true}},
                spec.config ? {config: spec.config} : {}), 'concat_' + k + '_');
            if (!sub) return;
            if (plan.x === null) { plan.x = sub.x; plan.xType = sub.xType; plan.xTitle = sub.xTitle; plan.xTitled = sub.xTitled; }
            else if (!plan.xTitled && sub.xTitled) { plan.xTitle = sub.xTitle; plan.xTitled = true; }
            (sub.xFields || [sub.x]).forEach(function(f) { if (f && plan.xFields.indexOf(f) < 0) plan.xFields.push(f); });
            paths = paths || sub.paths;
            // The panel's y title as Vega-Lite writes a layered axis's: its
            // layers' distinct titles, joined by a comma.
            var titles = [];
            sub.order.forEach(function(name) {
                var t = String(sub.units[name].title);
                if (titles.indexOf(t) < 0) titles.push(t);
                plan.units[name] = Object.assign({}, sub.units[name], {index: plan.order.length, panel: k, series: sub.series,
                    xTitle: sub.xTitle, xType: sub.xType});
                plan.order.push(name);
            });
            if (!wrapped) plan.panelTitles[k] = titles.join(', ');
        });
        if (!plan.order.length || !(paths || aov.readout === true)) return null;
        return plan;
    },
    // The plot area a stack's readout spans: from its top panel's to its
    // bottom panel's.
    _readoutSpan: function(scopes) {
        if (!scopes.length) return null;
        var x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        scopes.forEach(function(s) {
            x0 = Math.min(x0, s.x); y0 = Math.min(y0, s.y);
            x1 = Math.max(x1, s.x + s.width); y1 = Math.max(y1, s.y + s.height);
        });
        return {group: null, x: x0, y: y0, width: x1 - x0, height: y1 - y0};
    },
    _readoutAllItems: function(plan, scopes) {
        var self = this;
        return [].concat.apply([], scopes.map(function(s) { return self._readoutItems(plan, s); }));
    },
    _readoutState: function(id) {
        return this._readouts[id] || (this._readouts[id] = {plan: null, box: null, rule: null, key: null, tip: false,
            at: null, held: false, slides: false});
    },
    _readoutOwnsLink: function(id) {
        var st = this._readouts[id], link = this._link(id);
        if (!st || !st.plan || !link) return false;
        return link.key === st.plan.x || (!!st.plan.xFields && st.plan.xFields.indexOf(link.key) >= 0);
    },
    // Called on every embed: the plan for the spec just drawn, and (once per
    // element) the pointer listeners.
    _attachReadout: function(id) {
        var self = this, el = self._els[id], st = self._readoutState(id);
        var cur = self._cur[id];
        st.plan = self._readoutPlan(cur && cur.spec);
        st.box = st.rule = null;     // vega-embed emptied the element
        self._syncReadoutInput(id);
        self._attachReadoutElement(id, el);
    },
    // Apart from _attachReadout, so the element holds neither the spec nor a
    // view (see _attachTouchElement).
    _attachReadoutElement: function(id, el) {
        var self = this;
        if (!el || el._aovReadout) return;
        el._aovReadout = true;
        var mine = function() { return self._els[id] === el; };
        el.addEventListener('pointermove', function(ev) {
            if (mine() && ev.pointerType !== 'touch') self._readoutPointer(id, ev);
        });
        el.addEventListener('pointerleave', function(ev) {
            if (mine() && ev.pointerType !== 'touch') self._readoutHide(id, true);
        });
        // Where a sideways swipe is the readout's, the browser no longer
        // cancels the pointer, so Vega's drag to pan would move the axes under
        // the finger. Vega listens on the drawing and the window.
        el.addEventListener('pointermove', function(ev) {
            var st = mine() && self._readouts[id], t = self._touches[id];
            if (st && st.slides && (ev.pointerType === 'touch' || (t && t.slide))) ev.stopPropagation();
        }, true);
        // The browser took the swipe over, to scroll.
        el.addEventListener('pointercancel', function() { if (mine()) self._slideEnd(id); });
        el.addEventListener('keydown', function(ev) { if (mine() && ev.target === el) self._readoutKey(id, ev); });
        el.addEventListener('blur', function() { if (mine()) self._readoutHide(id, true); });
    },
    // What lets a finger and the keyboard reach the readout: the plot element
    // is a named tab stop, and a sideways swipe on it is the readout's
    // (`touch-action`; vertical swipes and pinches stay the browser's). Not
    // where that swipe scrolls something (_swipeScrolls), nor on a figure with
    // a brush, which a drag draws. Kept current by every embed, by what
    // resizes the frame, by a page zoom and by each touch.
    _syncReadoutInput: function(id) {
        var el = this._els[id], st = this._readouts[id], self = this;
        if (!el || !st) return;
        if (!st.plan) { st.slides = false; this._dropReadoutInput(el); return; }
        st.slides = !this._hasBrush(this._cur[id].spec) && !this._swipeScrolls(el);
        el.style.touchAction = st.slides ? 'pan-y pinch-zoom' : '';
        el.setAttribute('data-aov-readout', '');
        el.setAttribute('tabindex', '0');
        var text = this._texts(el);
        el.setAttribute('aria-description', text('readout_keys'));
        // Vega names its container by the spec's description (_withDescription),
        // and every plot without one "Vega visualization".
        if (!el.hasAttribute('role')) el.setAttribute('role', 'figure');
        if (!this._cur[id].spec.description && !el.closest('[data-aov-description]')) {
            el.setAttribute('aria-label', this._figureName(el) || this._specTitle(id) || text('untitled'));
        }
        if (this._zoomListener || !window.visualViewport) return;
        this._zoomListener = function() {
            Object.keys(self._readouts).forEach(function(id) { self._syncReadoutInput(id); });
        };
        window.visualViewport.addEventListener('resize', this._zoomListener, {passive: true});
    },
    _dropReadoutInput: function(el) {
        if (!el.hasAttribute('data-aov-readout')) return;
        ['data-aov-readout', 'tabindex', 'aria-description'].forEach(function(a) { el.removeAttribute(a); });
        el.style.touchAction = '';
    },
    // Whether the figure has a selection the reader draws by dragging over the
    // plot. A selection bound to the scales (pan and zoom) or a legend is none.
    _hasBrush: function(spec) {
        var self = this;
        if (!spec || typeof spec !== 'object') return false;
        return (Array.isArray(spec.params) ? spec.params : []).some(function(p) {
            var type = p.select && (p.select.type || p.select);
            return (type === 'interval' || type === 'region') && !p.bind;
        }) || [].concat(spec.spec || [], spec.layer || [], spec.vconcat || [], spec.concat || [])
            .some(function(s) { return self._hasBrush(s); });
    },
    // Whether a sideways swipe on `el` scrolls something: a scroller around it
    // (its own frame first), or the page where the reader sees only part of
    // its width, as on a phone that zoomed into a desktop layout.
    _swipeScrolls: function(el) {
        var doc = document.documentElement, body = document.body, wide = function(n) { return n.scrollWidth - n.clientWidth > 2; };
        for (var n = el; n && n !== body && n !== doc; n = n.parentElement) {
            if (wide(n) && /auto|scroll/.test(getComputedStyle(n).overflowX)) return true;
        }
        var flow = getComputedStyle(doc).overflowX;
        if (flow === 'visible' && body) flow = getComputedStyle(body).overflowX;
        var page = /hidden|clip/.test(flow) ? doc.clientWidth : Math.max(doc.clientWidth, doc.scrollWidth);
        return page - (window.visualViewport ? window.visualViewport.width : doc.clientWidth) > 2;
    },
    // The arrow keys on a focused plot: → and ← step the readout to the next
    // and previous x that has data, on into the neighbouring panel at a
    // panel's end, Home and End go to its first and last x, Escape hides it.
    // With no readout shown, → starts at the figure's first x and ← at its
    // last. A plot wider than its frame scrolls along.
    _readoutKey: function(id, ev) {
        var st = this._readouts[id], view = this.views[id], self = this;
        if (!st || !st.plan || !view || ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
        if (ev.key === 'Escape') {
            if (!st.at) return;
            // The readout goes, and the dialog around the plot stays.
            ev.preventDefault();
            ev.stopPropagation();
            this._readoutHide(id, true);
            return;
        }
        var step = {ArrowRight: 1, ArrowLeft: -1, Home: 1, End: -1}[ev.key];
        if (!step) return;
        var scopes = this._readoutScopes(view, st.plan);
        var panels = (st.plan.stacked ? [this._readoutSpan(scopes)] : scopes).filter(Boolean).map(function(scope) {
            var items = st.plan.stacked ? self._readoutAllItems(st.plan, scopes) : self._readoutItems(st.plan, scope);
            return {scope: scope, items: items, stops: self._readoutStops(items, scope)};
        }).filter(function(p) { return p.stops.length; });
        if (!panels.length) return;
        ev.preventDefault();
        var at = st.at, k = at ? panels.findIndex(function(p) { return p.scope.x === at.x && p.scope.y === at.y; }) : -1;
        var i;
        if (ev.key === 'Home' || ev.key === 'End') {
            k = Math.max(k, 0);
            i = step > 0 ? 0 : panels[k].stops.length - 1;
        } else if (k < 0) {
            k = step > 0 ? 0 : panels.length - 1;
            i = step > 0 ? 0 : panels[k].stops.length - 1;
        } else {
            i = this._stopNear(panels[k].stops, at.value) + step;
        }
        // An x that has nothing to list (a cloud of points) is passed over.
        for (; panels[k]; k += step, i = panels[k] && step < 0 ? panels[k].stops.length - 1 : 0) {
            for (; i >= 0 && i < panels[k].stops.length; i += step) {
                var hits = this._readoutHits(panels[k].items, panels[k].stops[i]);
                if (!this._readoutEntries(view, st.plan, hits).length) continue;
                this._readoutReveal(id, view, panels[k].stops[i].x);
                this._readoutShow(id, view, this._readoutFrame(view), panels[k].scope, hits, panels[k].items, true);
                return;
            }
        }
    },
    // The x positions the arrow keys stop at in a panel, left to right: each x
    // value drawn inside it, and each histogram bin that holds none of them.
    _readoutStops: function(items, scope) {
        var values = new Map(), bins = new Map();
        items.forEach(function(c) {
            if (c.x < scope.x - 0.5 || c.x > scope.x + scope.width + 0.5) return;
            if (c.binned) { bins.set(c.lo + ' ' + c.hi, {value: c.value, x: c.x, bin: c}); return; }
            // A ribbon's interval drawing dodges its series around the x.
            var s = values.get(c.value);
            if (!s) values.set(c.value, s = {value: c.value, lo: c.x, hi: c.x});
            s.lo = Math.min(s.lo, c.x);
            s.hi = Math.max(s.hi, c.x);
            s.x = (s.lo + s.hi) / 2;
        });
        var stops = Array.from(values.values());
        bins.forEach(function(b) {
            if (!stops.some(function(s) { return !s.bin && s.value >= b.bin.lo && s.value <= b.bin.hi; })) stops.push(b);
        });
        return stops.sort(function(a, b) { return a.x - b.x; });
    },
    // The stop at x value `v`, or the nearest one when its rows have gone.
    _stopNear: function(stops, v) {
        var best = 0;
        stops.forEach(function(s, i) { if (Math.abs(s.value - v) < Math.abs(stops[best].value - v)) best = i; });
        return best;
    },
    // The items a readout lists at an x value, or at a histogram bin.
    _readoutHits: function(items, at) {
        var bins = items.filter(function(c) { return c.binned; }), b = at.bin;
        if (!b) return items.filter(function(c) { return !c.binned && c.value === at.value; }).concat(this._readoutBinsAt(bins, at.value));
        return bins.filter(function(c) { return c.unit === b.unit && c.lo === b.lo && c.hi === b.hi; })
            .concat(this._readoutBinsAt(bins.filter(function(c) { return c.unit !== b.unit; }), b.value));
    },
    // Scroll the plot's frame until view coordinate `x` is clear of its edges.
    _readoutReveal: function(id, view, x) {
        var el = this._els[id], area = el && el.closest('.aov-plot-area');
        if (!area || area.scrollWidth - area.clientWidth <= 2) return;
        var left = area.getBoundingClientRect().left + area.clientLeft, pad = Math.min(48, area.clientWidth / 4);
        var at = this._readoutFrame(view).left + x, first = left + pad, last = left + area.clientWidth - pad;
        if (at < first) area.scrollLeft += at - first;
        else if (at > last) area.scrollLeft += at - last;
    },
    // Where the view's plot coordinates start, in client coordinates: its
    // drawing's corner plus the view origin and padding, as Vega maps the
    // pointer (see test/mark_click.js).
    _readoutFrame: function(view) {
        var c = view.container(), d = c && (c.querySelector('canvas') || c.querySelector('svg'));
        if (!d) return null;
        var r = d.getBoundingClientRect(), o = view.origin(), p = view.padding();
        return {left: r.left + o[0] + (p.left || 0), top: r.top + o[1] + (p.top || 0)};
    },
    // The plot areas a readout can show in: each facet cell, or the one view.
    _readoutScopes: function(view, plan) {
        var root = view.scenegraph().root, frame = root && root.items && root.items[0];
        if (!frame) return [];
        if (plan.stacked || plan.wrapped) {
            var panels = [];
            (frame.items || []).forEach(function(m) {
                if (m.marktype === 'group' && /^concat_\d+_group$/.test(m.name || '')) (m.items || []).forEach(function(g) {
                    panels.push({group: g, x: g.x || 0, y: g.y || 0, width: g.width || 0, height: g.height || 0});
                });
            });
            return panels;
        }
        if (!plan.faceted) return [{group: frame, x: 0, y: 0, width: view.width(), height: view.height()}];
        var out = [];
        (frame.items || []).forEach(function(m) {
            if (m.marktype === 'group' && m.name === 'cell') (m.items || []).forEach(function(g) {
                out.push({group: g, x: g.x || 0, y: g.y || 0, width: g.width || 0, height: g.height || 0});
            });
        });
        return out;
    },
    // Every drawn item of the plan's units in a scope, with its x in view
    // coordinates and its row's x value (a number: Vega holds dates as
    // epoch milliseconds). Binned histogram bars also carry `[lo, hi]` and
    // their horizontal pixel span `[x1, x2]`.
    _readoutItems: function(plan, scope) {
        var self = this, out = [];
        (function walk(group, dx) {
            (group.items || []).forEach(function(m) {
                if (m.marktype === 'group') {
                    if (m.role === 'scope') (m.items || []).forEach(function(g) { walk(g, dx + (g.x || 0)); });
                    return;
                }
                var u = m.role === 'mark' && plan.units[m.name];
                if (!u) return;
                (m.items || []).forEach(function(it) {
                    var d = it.datum;
                    if (typeof it.x !== 'number') return;
                    if (u.bin) {
                        var bounds = self._readoutBinBounds(d, u.bin);
                        if (!bounds) return;
                        var ex = typeof it.x2 === 'number' ? it.x2 : it.x + (typeof it.width === 'number' ? it.width : 0);
                        var x1 = Math.min(it.x, ex), x2 = Math.max(it.x, ex);
                        out.push({unit: u, item: it, datum: d, x: dx + (x1 + x2) / 2, x1: dx + x1, x2: dx + x2,
                            value: (bounds[0] + bounds[1]) / 2, lo: bounds[0], hi: bounds[1], binned: true});
                        return;
                    }
                    var v = d && d[u.x];
                    if (v instanceof Date) v = +v;
                    // An edged bar's time column may be the text written; its
                    // edges are epoch milliseconds either way.
                    if (u.edges && d && typeof v !== 'number') v = (+d[u.edges.lo] + +d[u.edges.hi]) / 2;
                    if (typeof v !== 'number' || !isFinite(v)) return;
                    // An edged bar stands at its middle, not its left edge.
                    var ix = it.x + (u.edges && typeof it.width === 'number' ? it.width / 2 : 0);
                    out.push({unit: u, item: it, datum: d, x: dx + ix, value: v});
                });
            });
        })(scope.group, scope.x);
        return out;
    },
    // Binned histogram bars whose half-open interval `[lo, hi)` (closed at
    // each unit's top edge) contains data value `v`.
    _readoutBinsAt: function(bins, v) {
        if (!bins.length) return [];
        var maxHi = {};
        bins.forEach(function(b) {
            var k = b.unit.index;
            if (maxHi[k] === undefined || b.hi > maxHi[k]) maxHi[k] = b.hi;
        });
        return bins.filter(function(b) {
            return (v >= b.lo && v < b.hi) || (v === b.hi && b.hi === maxHi[b.unit.index]);
        });
    },
    _readoutPointer: function(id, ev) {
        var st = this._readouts[id], view = this.views[id];
        if (!st || !st.plan || !view) return;
        var f = this._readoutFrame(view);
        if (!f) return;
        // Vega has already picked the mark on this pointermove. Match the
        // exact item in this panel's inspectable layers, even if a nearby
        // line sample is closer in x. These records live for one move only.
        var hit = ev.item && ev.item.isVoronoi ? this._overlayPoint(ev) : ev.item;
        this._readoutAt(id, view, f, ev.clientX - f.left, ev.clientY - f.top, hit || null);
    },
    // Show the readout for view coordinates (px, py), on the drawn item `hit`
    // or on none (null).
    _readoutAt: function(id, view, f, px, py, hit) {
        var st = this._readouts[id];
        var inside = function(s) { return px >= s.x && px <= s.x + s.width && py >= s.y && py <= s.y + s.height; };
        var scopes = this._readoutScopes(view, st.plan), scope, items;
        if (st.plan.stacked) {
            scope = this._readoutSpan(scopes);
            items = scope && inside(scope) ? this._readoutAllItems(st.plan, scopes) : [];
        } else {
            scope = scopes.filter(inside)[0];
            items = scope ? this._readoutItems(st.plan, scope) : [];
        }
        if (!items.length) { this._readoutHide(id, true); return; }
        var pts = [], bins = [];
        for (var k = 0; k < items.length; k++) (items[k].binned ? bins : pts).push(items[k]);
        var nearest = function(arr) {
            var b = arr[0];
            for (var i = 1; i < arr.length; i++) if (Math.abs(arr[i].x - px) < Math.abs(b.x - px)) b = arr[i];
            return b;
        };
        // 1. Direct hit on a scatter observation: pin its exact x (0.2.162).
        for (var i = 0; i < pts.length; i++) {
            var c = pts[i];
            if (c.item === hit && hit.mark.marktype === 'symbol' && !c.unit.y2) {
                c.hovered = true;
                var atPt = pts.filter(function(p) { return p.value === c.value; }).concat(this._readoutBinsAt(bins, c.value));
                this._readoutShow(id, view, f, scope, atPt, items, true);
                return;
            }
        }
        // 2. Direct hit on a histogram bar: keep that bin even near a bin edge,
        // and pair it with the nearest continuous point inside the bin when one exists.
        var hitBar = null;
        for (var bi = 0; bi < bins.length; bi++) {
            if (bins[bi].item === hit) { hitBar = bins[bi]; break; }
        }
        if (hitBar) {
            hitBar.hovered = true;
            var maxHi = hitBar.hi;
            bins.forEach(function(b) { if (b.unit === hitBar.unit && b.hi > maxHi) maxHi = b.hi; });
            var inBin = pts.filter(function(p) {
                return (p.value >= hitBar.lo && p.value < hitBar.hi) || (p.value === hitBar.hi && hitBar.hi === maxHi);
            });
            if (!inBin.length) inBin = pts.filter(function(p) { return p.value >= hitBar.lo && p.value <= hitBar.hi; });
            var sameBins = bins.filter(function(b) { return b.unit === hitBar.unit && b.lo === hitBar.lo && b.hi === hitBar.hi; });
            var otherBins = bins.filter(function(b) { return b.unit !== hitBar.unit; });
            var atBar;
            if (inBin.length) {
                var bp = nearest(inBin);
                atBar = pts.filter(function(p) { return p.value === bp.value; })
                    .concat(sameBins, this._readoutBinsAt(otherBins, bp.value));
            } else {
                atBar = sameBins.concat(this._readoutBinsAt(otherBins, hitBar.value));
            }
            this._readoutShow(id, view, f, scope, atBar, items, true);
            return;
        }
        // 3. Pointer away from marks (or on a line/area): match the nearest
        // continuous x plus any containing histogram bin; when the pointer sits
        // over a bin column with no continuous point inside it (a sparse line,
        // bars past the curve, or a histogram with `readout=true`), show the bin.
        var pxBins = bins.filter(function(b) { return px >= b.x1 - 1 && px <= b.x2 + 1; });
        var pxBin = pxBins.length ? nearest(pxBins) : null;
        if (pts.length) {
            var bestPt = nearest(pts);
            var binAlone = pxBin && !(bestPt.value >= pxBin.lo && bestPt.value <= pxBin.hi);
            this._readoutShow(id, view, f, scope, this._readoutHits(items, binAlone ? {bin: pxBin} : bestPt), items, true);
            return;
        }
        this._readoutShow(id, view, f, scope, this._readoutHits(items, {bin: pxBin || nearest(bins)}), items, true);
    },
    // Show the x a link-group member announced: the first panel that has it.
    // `given` is the link the key is written by (_linkKeyText), the plot's
    // own by default.
    _readoutAtKey: function(id, key, given) {
        var self = this;
        self.whenReady(id, function(view) {
            var st = self._readouts[id], link = given || self._link(id);
            if (!st || !st.plan || !link) return;
            var f = self._readoutFrame(view);
            if (!f) return;
            var scopes = self._readoutScopes(view, st.plan);
            var matchKey = function(all) {
                var pts = all.filter(function(c) { return !c.binned && self._linkKeyText(link, c.value) === key; });
                if (pts.length) return pts.concat(self._readoutBinsAt(all.filter(function(c) { return c.binned; }), pts[0].value));
                return all.filter(function(c) { return self._linkKeyText(link, c.value) === key; });
            };
            if (st.plan.stacked) {
                var every = self._readoutAllItems(st.plan, scopes), span = self._readoutSpan(scopes);
                var hit = matchKey(every);
                if (hit.length && span) self._readoutShow(id, view, f, span, hit, every, false); else self._readoutHide(id, false);
                return;
            }
            for (var i = 0; i < scopes.length; i++) {
                var all = self._readoutItems(st.plan, scopes[i]);
                var at = matchKey(all);
                if (at.length) { self._readoutShow(id, view, f, scopes[i], at, all, false); return; }
            }
            self._readoutHide(id, false);
        });
    },
    // One entry per series at the shown x, in the colour scale's order (the
    // legend's), then the uncoloured layers in layer order. In a stack, one
    // entry per panel and series, panel by panel from the top: a name shared
    // by two panels (a scenario in each) is two series of two quantities.
    // Within one name, each y field the value layers draw is a row of its
    // own: layers of one title that plot different columns (an observed
    // mean and a fitted curve) are two quantities, and neither value hides
    // the other. Such rows take their fields' tooltip titles when those tell
    // them apart. An interval layer (`y2`) belongs to the value layer drawn
    // next after it (a band under its line, a rule under its point), else
    // the one drawn last before it; with no value layer it is a row alone.
    _readoutEntries: function(view, plan, at) {
        var self = this, groups = {}, glist = [], list = [], stacked = !!plan.stacked;
        at.forEach(function(c) {
            var u = c.unit, d = c.datum, field = stacked || plan.wrapped ? u.series : plan.series;
            // A panel with its own axis title (`config(facet=(; ylabels))`)
            // names its uncoloured series by it.
            var title = self._panelTitle(plan.panel && plan.panel.y, d, u.title);
            var name = u.color ? d[u.color] : u.label !== null ? u.label :
                (field && d[field] !== undefined ? d[field] : title);
            name = String(name);
            var key = stacked ? u.panel + '\u0000' + name : name;
            var g = groups[key];
            if (!g) { g = groups[key] = {name: name, panel: stacked ? u.panel : null, colored: false, units: {}}; glist.push(g); }
            if (u.color) g.colored = true;
            (g.units[u.index] = g.units[u.index] || []).push(c);
        });
        glist.forEach(function(g) {
            var rows = [], byField = {}, intervals = [];
            var row = function(first, binned) {
                var r = {name: g.name, panel: g.panel, first: first, colour: null, indices: [], units: {}, tip: null,
                    binned: !!binned, bin: null};
                rows.push(r);
                return r;
            };
            Object.keys(g.units).map(Number).sort(function(a, b) { return a - b; }).forEach(function(k) {
                var cs = g.units[k], u = cs[0].unit, b = !!u.bin;
                if (u.y2) { intervals.push(k); return; }
                var fk = (b ? 'bin\u0000' : '') + u.y;
                var r = byField[fk] || (byField[fk] = row(k, b));
                r.indices.push(k);
                r.units[k] = cs;
                if (b && !r.bin) r.bin = [cs[0].lo, cs[0].hi];
                if (r.tip === null) r.tip = u.tip;
            });
            if (!rows.length) row(intervals[0], false);
            var nonBinned = rows.filter(function(r) { return !r.binned; });
            var targets = nonBinned.length ? nonBinned : rows;
            intervals.forEach(function(k) {
                var next = null, prev = null;
                targets.forEach(function(r) {
                    r.indices.forEach(function(i) {
                        if (i > k && (next === null || i < next.i)) next = {i: i, r: r};
                        if (i < k && (prev === null || i > prev.i)) prev = {i: i, r: r};
                    });
                });
                var r = next ? next.r : prev ? prev.r : targets[0];
                r.units[k] = g.units[k];
                r.first = Math.min(r.first, k);
            });
            if (rows.length > 1 && !g.colored) {
                var tips = rows.map(function(r) { return r.tip; });
                var distinct = tips.every(function(t, i) { return t && t !== g.name && tips.indexOf(t) === i; });
                if (distinct) rows.forEach(function(r) { r.name = r.tip; });
            }
            rows.forEach(function(r) { list.push(r); });
        });
        var point = null;
        list.forEach(function(s) {
            // The series' colour: a line's or rule's stroke, an area's or
            // bar's fill, else a point's (never the white of a median dot).
            Object.keys(s.units).forEach(function(k) {
                s.units[k].forEach(function(c) {
                    var it = c.item, rank = {line: 0, trail: 0, rule: 0, area: 1, bar: 1}[c.unit.mark];
                    var col = rank === 0 ? it.stroke : rank === 1 ? it.fill :
                        (it.fill && !/^(#fff(fff)?|white)$/i.test(it.fill) ? it.fill : it.stroke);
                    if (rank === undefined) rank = 2;
                    if (col && (s.rank === undefined || rank < s.rank)) { s.colour = col; s.rank = rank; }
                    if (c.hovered) {
                        if (c.binned) s.hovered = true;
                        else point = {row: s, value: +c.datum[c.unit.y], colour: col, tooltip: it.tooltip,
                            name: c.unit.color ? String(c.datum[c.unit.color]) : s.name, single: s.units[k].length === 1};
                    }
                });
            });
        });
        list.forEach(function(s) {
            s.median = null; s.lo = null; s.hi = null; s.single = []; s.banded = false;
            Object.keys(s.units).forEach(function(k) {
                var cs = s.units[k], u = cs[0].unit;
                // A band at this x, with bounds or not: the series is an estimate.
                if (u.y2) s.banded = true;
                cs.forEach(function(c) {
                    var a = +c.datum[u.y], b = u.y2 ? +c.datum[u.y2] : NaN;
                    if (isFinite(a) && isFinite(b)) {
                        var lo = Math.min(a, b), hi = Math.max(a, b);
                        if (s.lo === null || hi - lo > s.hi - s.lo) { s.lo = lo; s.hi = hi; }
                    }
                });
                // A line's value is its median; one point of a layer is a
                // value, a cloud of them (single runs) is not read out.
                if (u.y2) return;
                if (this._READOUT_PATHS[u.mark]) s.median = +cs[0].datum[u.y];
                else if (cs.length === 1) s.single.push(+cs[0].datum[u.y]);
            }, this);
            if (s.median === null && s.single.length) s.median = s.single[0];
        }, this);
        list = list.filter(function(s) { return s.median !== null || s.lo !== null; });
        // With no comparison to show, keep the point's full tooltip if it has one.
        if (point && (list.length || !point.tooltip)) {
            // Promote a point already shown (including its own interval).
            // A single run from a cloud gets its own row, never the fit's
            // interval, even when both layers use the same y field.
            var row = point.row;
            if (!point.single || row.median !== point.value) {
                row = {name: row.name, panel: row.panel, colour: point.colour, median: point.value, lo: null, hi: null};
                list.push(row);
            }
            if (row.name !== point.name) row.name = point.name + ' · ' + row.name;
            row.hovered = true;
        }
        var domain = [];
        try { domain = view.scale('color').domain().map(String); } catch (e) { domain = []; }
        return list.sort(function(a, b) {
            if (a.panel !== b.panel) return a.panel - b.panel;
            if (a.hovered !== b.hovered) return a.hovered ? -1 : 1;
            var ia = domain.indexOf(a.name), ib = domain.indexOf(b.name);
            if ((ia < 0) !== (ib < 0)) return ia < 0 ? 1 : -1;
            return ia !== ib ? ia - ib : a.first - b.first;
        });
    },
    // A value and its interval at the precision the interval supports: the
    // second significant digit of its width, at any magnitude (a width of
    // 586,019 rounds to ten thousands, `2,240,000 (1,960,000–2,550,000)`),
    // halves away from zero; where the width is zero or only rounding error,
    // each at three significant digits (`_shortText`). All grouped, in the
    // plot's locale (`locale_config`). The place is 10^e, e
    // the width's decade less one; `+ 1e-12` keeps an exact power of ten in
    // its own decade. From 10,000 on, counted once rounded, an interval's
    // numbers are written in the unit of the largest, in the words of
    // `words` (`_compactWords`): `2,24 Mio. (1,96–2,55 Mio.)`, the unit
    // moving the point only.
    // Without an interval (decision `0n8bisj`): an estimate whose
    // bounds are missing (`s.banded`) as HTMXObjects' `format_interval`
    // writes it, from 10,000 on at two significant digits in its unit
    // (`1,4 Mio.`); a plain line's whole number exactly (`2.243.517`), any
    // other value at four significant digits, from 10,000 on in its unit
    // (`2,238 Mio.`). Below 10,000 an estimate is written at three
    // significant digits that never cut a whole unit, a plain value at four.
    // LOCKSTEP: `_estimate_expr` and the calculates before it in
    // src/analysis_to_vl.jl (the tooltip row; the same arithmetic, so both
    // show the same text).
    _readoutText: function(view, s, words) {
        var loc = view.locale ? view.locale() : null;
        var fmt = function(spec) { return loc && loc.format ? loc.format(spec) : function(v) { return String(v); }; };
        if (s.lo === null) return this._loneText(fmt, s.median, !!s.banded, words);
        var vals = s.median === null ? [s.lo, s.hi] : [s.median, s.lo, s.hi];
        var w = s.hi - s.lo, max = Math.max.apply(null, vals.map(Math.abs));
        var sets = isFinite(w) && w > 1e-12 * Math.max(Math.abs(s.lo), Math.abs(s.hi));
        var e = sets ? Math.max(-10, Math.floor(Math.log(w) / Math.LN10 + 1e-12) - 1) :
            max > 0 && isFinite(max) ? Math.floor(Math.log(max) / Math.LN10 + 1e-12) - 2 : -2;
        var sep = s.lo < 0 || s.hi < 0 ? ' – ' : '–';
        var unit = this._compactUnit(vals, e, words), self = this;
        // Whole counts (`s.counts`, a predictive histogram's) drop the zeros the
        // place would give them.
        var f, a = '', b = '', kind = s.counts ? '~f' : 'f';
        if (!sets) {
            var scale = Math.pow(10, unit ? unit.power : 0);
            if (unit) { a = unit.before; b = unit.after; }
            f = function(v) { return self._shortText(fmt, v / scale); };
        } else if (unit) {
            var inUnit = fmt(',.' + Math.max(0, unit.power - e) + kind);
            a = unit.before; b = unit.after;
            f = function(v) {
                var n = e > 0 ? Math.round(Math.abs(v) / Math.pow(10, e)) : Math.round(Math.abs(v) * Math.pow(10, -e));
                return inUnit((v < 0 ? -1 : 1) * n * Math.pow(10, e - unit.power));
            };
        } else {
            var place = Math.pow(10, e), fixed = fmt(',.' + Math.min(10, Math.max(0, -e)) + kind);
            f = function(v) { return fixed(e > 0 ? (v < 0 ? -1 : 1) * Math.round(Math.abs(v) / place) * place : v); };
        }
        var range = f(s.lo) + sep + a + f(s.hi) + b;
        return s.median === null ? range : a + f(s.median) + b + ' (' + range + ')';
    },
    // Four significant digits for a numeric heading or a plain fraction.
    // Split before localising so the exponent survives any decimal separator
    // or digit set. toExponential also handles subnormals and rounding carries.
    _readoutNumber: function(fmt, v) {
        var a = Math.abs(v);
        return (a > 0 && a < 1e-4 && this._powerText(fmt, v, 4)) || fmt('.4~r')(v);
    },
    // `v` at `p` significant digits as a power of ten, `3,81·10⁻⁵`; null for
    // one that rounds up to 10⁻⁴, which is written in full.
    /* standalone */ _powerText: function(fmt, v, p) {
        var m = /^(.+)e([+-])(\d+)$/.exec(Number(v).toExponential(p - 1));
        if (m[2] === '-' && m[3] === '4') return null;
        return fmt('.' + (p - 1) + '~f')(+m[1]) + '·10' + (m[2] === '-' ? '⁻' : '') +
            m[3].replace(/\d/g, function(d) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]; });
    } /* end standalone */,
    // A number without an interval (`_readoutText`): `estimate` for one
    // whose band has no bounds here.
    /* standalone */ _loneText: function(fmt, v, estimate, words) {
        var a = Math.abs(v);
        if (!(a > 0 && isFinite(a))) return fmt(',.4~r')(v);
        if (!estimate && a < 1) return this._readoutNumber(fmt, v);
        if (!estimate && Number.isInteger(v)) return fmt(',.0f')(v);
        var d = Math.floor(Math.log(a) / Math.LN10 + 1e-12);
        var e = estimate ? this._lonePlace(a, d) : d - 3;
        var unit = this._compactUnit([v], e, words);
        if (!unit) return estimate ? this._shortText(fmt, v) : fmt(',.4~r')(v);
        var n = e > 0 ? Math.round(a / Math.pow(10, e)) : Math.round(a * Math.pow(10, -e));
        var digits = Math.max(0, unit.power - e);
        return unit.before + fmt(',.' + digits + (estimate ? 'f' : '~f'))((v < 0 ? -1 : 1) * n * Math.pow(10, e - unit.power)) + unit.after;
    } /* end standalone */,
    // A number at three significant digits that never cut a whole unit, as
    // HTMXObjects writes one whose precision nothing states (`12.3`, `1,235`).
    // `r` rounds the binary value: the factor makes a decimal half such as
    // 12.35 (12.3499…) round up. A number the rounding changed keeps its
    // zeros, 1.0004 is `1.00`; one that three digits state exactly, as it
    // reads at twelve, stays short: `7`, `12.5`. LOCKSTEP: `_short_expr` in
    // src/analysis_to_vl.jl.
    _shortText: function(fmt, v) {
        var a = Math.abs(v), w = v * 1.000000000000001;
        if (a >= 100 && a < 1e15) return fmt(',.0f')(v);
        return fmt(fmt('.12~r')(w) === fmt('.3~r')(w) ? ',.3~r' : ',.3r')(w);
    },
    // The place an estimate without bounds is rounded at, as HTMXObjects'
    // compact rounding writes it: one below its decade `d`, no finer than
    // its unit, one up after a carry; a carry into the next unit rounds at
    // its decade. LOCKSTEP: `_estimate_place_expr` in src/analysis_to_vl.jl.
    _lonePlace: function(a, d) {
        var u0 = d < 3 ? 0 : Math.min(3 * Math.floor(d / 3), 12), p0 = Math.min(d - 1, u0);
        var carry = Math.round(a / Math.pow(10, p0)) * Math.pow(10, p0) >= Math.pow(10, d + 1);
        return carry && (d + 1) % 3 === 0 && d + 1 <= 12 ? d : carry && p0 < u0 ? p0 + 1 : p0;
    },
    // The unit an interval's numbers `vals` are written in, rounded at 10^e:
    // `{power, before, after}` for the largest once rounded, from `words.from`
    // up and below 10^15; null (in full) below, without words, or past a
    // trillion's range. LOCKSTEP: `_estimate_size_expr` / `_estimate_unit_expr`
    // in src/analysis_to_vl.jl.
    /* standalone */ _compactUnit: function(vals, e, words) {
        if (!words) return null;
        var a = Math.max.apply(null, vals.map(Math.abs));
        var s = e > 0 ? Math.round(a / Math.pow(10, e)) * Math.pow(10, e) : Math.round(a * Math.pow(10, -e)) / Math.pow(10, -e);
        if (!(isFinite(s) && s >= words.from && s < 1e15)) return null;
        var k = Math.floor(Math.log(s) / Math.LN10 + 1e-12);
        var power = k >= 12 ? 12 : k >= 9 ? 9 : k >= 6 ? 6 : k >= 3 ? 3 : 0;
        if (!power) return null;
        var t = String(words[{3: 'thousand', 6: 'million', 9: 'billion', 12: 'trillion'}[power]]).split('{number}');
        return t.length === 2 ? {power: power, before: t[0], after: t[1]} : null;
    } /* end standalone */,
    // The words a plot's large numbers are written in: its locale's
    // `compact` (`locale_config` sets it); English without a locale, as
    // Vega's own en-US; none (every number in full) for a number locale
    // that brings no words. LOCKSTEP: `_spec_compact_words` and
    // `_COMPACT_WORDS[:en]` in src/locales.jl.
    _COMPACT_EN: {thousand: '{number}k', million: '{number}M', billion: '{number}B', trillion: '{number}T', from: 10000},
    _compactWords: function(spec) {
        var loc = spec && spec.config && spec.config.locale;
        if (!loc) return this._COMPACT_EN;
        if (loc.compact) return loc.compact;
        return loc.number ? null : this._COMPACT_EN;
    },
    _readoutTimeText: function(loc, v, dateOnly) {
        var d = new Date(v);
        if (dateOnly) return loc ? loc.utcFormat('%Y-%m-%d')(d) : d.toISOString().slice(0, 10);
        var spec = d.getSeconds() ? '%Y-%m-%d %H:%M:%S' : '%Y-%m-%d %H:%M';
        return loc ? loc.timeFormat(spec)(d) : d.toString();
    },
    _readoutBinRange: function(view, plan, lo, hi, dateOnly) {
        var loc = view.locale ? view.locale() : null;
        if (loc && !loc.format) loc = null;
        if (plan.xType === 'temporal') {
            return this._readoutTimeText(loc, lo, dateOnly) + (dateOnly ? '–' : ' – ') + this._readoutTimeText(loc, hi, dateOnly);
        }
        var fmt = loc ? loc.format('') : String;
        return fmt(lo) + (lo < 0 || hi < 0 ? ' – ' : '–') + fmt(hi);
    },
    // The shown x: a date as `2026-03-15` when every x of the panel is a
    // date (Vega reads a Julia Date as UTC midnight), else a time as
    // `2026-03-15 17:00` in the local time Vega read it in; a number with
    // the x axis title.
    _readoutHeading: function(view, plan, v, dateOnly, datum) {
        var loc = view.locale ? view.locale() : null;
        if (loc && !loc.format) loc = null;
        if (plan.xType === 'temporal') return this._readoutTimeText(loc, v, dateOnly);
        return this._panelTitle(plan.panel && plan.panel.x, datum, plan.xTitle) + ': ' + (loc ? this._readoutNumber(loc.format, v) : String(v));
    },
    _readoutShow: function(id, view, f, scope, at, all, fromPointer) {
        var self = this, st = self._readouts[id], el = self._els[id];
        if (!st || !el || !at.length) return;
        var entries = self._readoutEntries(view, st.plan, at);
        if (!entries.length) { self._readoutHide(id, fromPointer); return; }
        self._positionedBox(el);
        var look = self._surfaceLook(el), er = el.getBoundingClientRect();
        if (!st.rule || !st.rule.isConnected) {
            st.rule = document.createElement('div');
            st.rule.className = 'aov-readout-rule';
            st.box = document.createElement('div');
            st.box.className = 'aov-readout';
            st.box.setAttribute('role', 'status');
            el.appendChild(st.rule);
            el.appendChild(st.box);
        }
        // The rule at the shown x: the drawn x of a continuous series' mark
        // (a ribbon's interval drawing dodges its series around it, so their
        // middle), or the bin midpoint when only histogram bars sit here.
        var ptsAt = at.filter(function(c) { return !c.binned; });
        var anchor = ptsAt.length ? ptsAt : at;
        // Where the arrow keys go on from: the x value, and the panel by its corner.
        st.at = {value: anchor[0].value, x: scope.x, y: scope.y};
        st.held = false;
        var xs = anchor.map(function(c) { return c.x; });
        var x = (Math.min.apply(null, xs) + Math.max.apply(null, xs)) / 2;
        var left = f.left - er.left + x, top = f.top - er.top + scope.y;
        var rs = st.rule.style;
        rs.cssText = 'position:absolute;pointer-events:none;z-index:2;width:0;border-left:1px solid ' + look.key +
            ';opacity:0.6;left:' + left + 'px;top:' + top + 'px;height:' + scope.height + 'px';
        var box = st.box;
        box.textContent = '';
        var head = document.createElement('div');
        head.style.fontWeight = '600';
        var link = self._link(id), DAY = 86400000;
        var dateOnly = link && self._readoutOwnsLink(id) && link.temporal ? link.temporal === 'date' :
            all.every(function(c) { return c.binned ? c.lo % DAY === 0 && c.hi % DAY === 0 : c.value % DAY === 0; });
        // A readout that follows the hovered panel heads it with that panel's
        // own x title (its x may be its own: `vconcat(…; linkxaxes=:none)`).
        var u0 = anchor[0].unit, hplan = st.plan.wrapped && u0 && u0.xTitle !== undefined ?
            Object.assign({}, st.plan, {xTitle: u0.xTitle, xType: u0.xType}) : st.plan;
        var headBin = !ptsAt.length ? [anchor[0].lo, anchor[0].hi] : null;
        if (headBin) {
            var range = self._readoutBinRange(view, hplan, headBin[0], headBin[1], dateOnly);
            head.textContent = hplan.xType === 'temporal' ? range :
                self._panelTitle(hplan.panel && hplan.panel.x, anchor[0].datum, hplan.xTitle) + ': ' + range;
        } else {
            head.textContent = self._readoutHeading(view, hplan, anchor[0].value, dateOnly, anchor[0].datum);
        }
        box.appendChild(head);
        // A stack's panels, top to bottom: a panel's rows sit indented under
        // its y title, unless that title already names every row (one
        // uncoloured series), which then reads as it does alone.
        var titles = st.plan.panelTitles || {}, groups = [];
        var cur = self._cur[id], words = self._compactWords(cur && cur.spec);
        entries.forEach(function(s) {
            var g = groups[groups.length - 1];
            if (!g || g.panel !== s.panel) groups.push(g = {panel: s.panel, rows: []});
            g.rows.push(s);
        });
        groups.forEach(function(g) {
            var title = g.panel === null ? undefined : titles[g.panel];
            var headed = title !== undefined && !g.rows.every(function(s) { return s.name === title; });
            if (headed) {
                var ph = document.createElement('div');
                ph.className = 'aov-readout-panel';
                ph.style.color = look.key;
                ph.textContent = title;
                box.appendChild(ph);
            }
            g.rows.forEach(function(s) {
                var row = document.createElement('div');
                // Keep the swatch beside the first line when a name wraps.
                row.style.cssText = 'display:flex;align-items:baseline';
                if (s.hovered) row.style.fontWeight = '600';
                if (headed) row.style.paddingLeft = '0.9em';
                var sw = document.createElement('span');
                sw.style.cssText = 'flex:none;width:0.6em;height:0.6em;border-radius:50%;margin-right:0.4em;' +
                    'background:' + (s.colour || look.key);
                row.appendChild(sw);
                var showBin = s.bin && (!headBin || s.bin[0] !== headBin[0] || s.bin[1] !== headBin[1]);
                var label = s.name + (showBin ? ' (' + self._readoutBinRange(view, hplan, s.bin[0], s.bin[1], dateOnly) + ')' : '');
                row.appendChild(document.createTextNode(label + ': ' + self._readoutText(view, s, words)));
                box.appendChild(row);
            });
        });
        // A fixed-width drawing can extend past its frame. Place the box
        // in the visible part, clear of the 2.5rem edge fades in aov.css.
        var frame = el.closest('.aov-plot-area') || el;
        var start = frame.getBoundingClientRect().left + frame.clientLeft - er.left - el.clientLeft;
        var end = start + frame.clientWidth, edges = frame.getAttribute('data-aov-continues');
        if (edges) {
            var fade = Math.min(2.5 * parseFloat(getComputedStyle(document.documentElement).fontSize), frame.clientWidth / 4);
            if (edges.includes('left')) start += fade;
            if (edges.includes('right')) end -= fade;
        }
        var bs = box.style;
        bs.cssText = 'position:absolute;pointer-events:none;z-index:3;padding:0.3em 0.55em;border-radius:4px;' +
            'font-size:12px;line-height:1.45;font-variant-numeric:tabular-nums;box-shadow:0 1px 3px rgba(0,0,0,0.15);' +
            'background:' + look.surface + ';color:' + look.color + ';border:1px solid ' + look.border + ';' +
            'box-sizing:border-box;width:max-content;white-space:normal;overflow-wrap:anywhere;max-width:' + (end - start) + 'px;' +
            'top:' + (top + 4) + 'px;left:' + start + 'px';
        // Prefer the right of the rule, then the left. If neither side
        // fits, keep the full text in the frame even across the rule.
        var width = box.getBoundingClientRect().width;
        var target = left + 10 + width <= end ? left + 10 : left - 10 - width;
        bs.left = Math.max(start, Math.min(target, end - width)) + 'px';
        var tip = document.getElementById('vg-tooltip-element');
        if (fromPointer && tip) { tip.style.visibility = 'hidden'; st.tip = true; }
        if (fromPointer && self._readoutOwnsLink(id)) {
            var key = self._linkKeyText(self._link(id), anchor[0].value);
            if (key !== st.key) { st.key = key; self._announceKey(id, key); }
        } else if (fromPointer && self._readoutOwnsData(id)) {
            // The rows of every entry the box lists, for the figure's tables.
            var rows = [];
            at.forEach(function(c) {
                self._dataKeysOf(id, c.datum).forEach(function(k) { if (rows.indexOf(k) === -1) rows.push(k); });
            });
            var text = rows.join(' ');
            if (text !== (st.dataKeys || '')) { st.dataKeys = text; self._announceData(id, rows); }
        }
    },
    // Hide the rule and box; `fromPointer` when the pointer left, which also
    // ends the readout's link announcement and gives the tooltip back.
    _readoutHide: function(id, fromPointer) {
        var st = this._readouts[id];
        if (!st) return;
        st.at = null;
        st.held = false;
        if (st.rule) st.rule.style.display = 'none';
        if (st.box) st.box.style.display = 'none';
        if (fromPointer && st.tip) {
            var tip = document.getElementById('vg-tooltip-element');
            if (tip) tip.style.visibility = '';
            st.tip = false;
        }
        if (fromPointer && st.key !== null) { st.key = null; this._announceKey(id, null); }
        if (fromPointer && st.dataKeys) { st.dataKeys = ''; this._announceData(id, []); }
    },

    // --- Plot data download / inline preview ---
    // Read inline data from a plot's view; returns array of objects.
    // Tries the named source first, falls back to common VL conventions.
    _plotData: function(id, name) {
        var view = this.views[id];
        if (!view) return null;
        name = name || 'source_0';
        try { return this._withoutPads(view.data(name)); } catch (e) { /* fall through */ }
        // Fallback: enumerate runtime data, return first non-empty array
        try {
            var runtime = view._runtime && view._runtime.data;
            if (runtime) {
                for (var k in runtime) {
                    try {
                        var d = view.data(k);
                        if (Array.isArray(d) && d.length) return this._withoutPads(d);
                    } catch (e) {}
                }
            }
        } catch (e) {}
        return null;
    },

    // A sparse facet grid's `__aov_pad` rows only keep its cells: they copy a
    // real row's values onto a combination that has no data.
    _withoutPads: function(rows) {
        return rows.filter(function(r) { return !r || r.__aov_pad !== true; });
    },

    // Whether a mark draws values from its rows: it is not a text mark, not
    // context, and a channel that shows values reads a column. Names on a map,
    // an uncoloured region and an outline draw none. A layer marked
    // `config(data_export=false)` is context, such as a reference line, though
    // it reads a column for its position: the server styles its marks
    // `aov-context`. LOCKSTEP: `_AOV_CONTEXT` (src/to_vegalite.jl).
    _NOT_VALUE_CHANNELS: {text: 1, tooltip: 1, description: 1, ariaRoleDescription: 1, href: 1, url: 1, cursor: 1},
    _isContextStyle: function(style) {
        return style === 'aov-context' || (Array.isArray(style) && style.indexOf('aov-context') !== -1);
    },
    _markDrawsValues: function(mark) {
        if (mark.type === 'text' || this._isContextStyle(mark.style)) return false;
        var update = (mark.encode && mark.encode.update) || {}, skip = this._NOT_VALUE_CHANNELS;
        return Object.keys(update).some(function(channel) {
            return !skip[channel] && [].concat(update[channel]).some(function(e) {
                return e && (typeof e.field === 'string' || /\bdatum\b/.test(e.signal || ''));
            });
        });
    },

    // The datasets the marks of a plot draw from, read off the Vega that
    // vega-embed compiled, in the order of its sources:
    // [{name, tags: {<__src value>: drawsValues}, untagged: drawsValues}, ...],
    // where `tags` holds the sources that marks filter the dataset to and
    // `untagged` is for marks that read all of it. A dataset no mark reads is
    // not there, such as the geometry a layer looks up by key. Vega scopes its
    // dataset names by group, so a facet's cells can reuse an outer `data_0`:
    // each name resolves to its root where it is defined. A fit drawn
    // from Julia's rows draws its source rows too, which its marks do not read.
    _drawnDatasets: function(id) {
        var result = this._results[id], vg = result && result.vgSpec;
        if (!vg) return null;
        var drawn = {}, self = this;
        (function walk(group, outer) {
            var scope = Object.create(outer);
            (group.data || []).forEach(function(d) {
                var up = d.source ? scope[d.source] : {root: d.name};
                if (!up) return;
                var tag = up.tag;
                (d.transform || []).forEach(function(t) {
                    var m = t.type === 'filter' && /datum\.__src === '([^']*)'/.exec(t.expr || '');
                    if (m) tag = m[1];
                });
                scope[d.name] = {root: up.root, tag: tag};
            });
            (group.marks || []).forEach(function(m) {
                var from = m.from || {};
                if (m.type === 'group') {
                    var cells = scope;
                    if (from.facet) {
                        cells = Object.create(scope);
                        cells[from.facet.name] = scope[from.facet.data];
                    }
                    walk(m, cells);
                    return;
                }
                var source = from.data && scope[from.data];
                if (!source) return;
                var d = drawn[source.root] = drawn[source.root] ||
                    {name: source.root, tags: {}, untagged: false, shownTags: {}, shown: false};
                var values = self._markDrawsValues(m), shown = !self._isContextStyle(m.style);
                if (source.tag === undefined) {
                    d.untagged = d.untagged || values;
                    d.shown = d.shown || shown;
                } else {
                    d.tags[source.tag] = d.tags[source.tag] || values;
                    d.shownTags[source.tag] = d.shownTags[source.tag] || shown;
                }
            });
        })(vg, {});
        var spec = (this._cur[id] || {}).spec;
        this._fitLines(spec).forEach(function(l) {
            var fit = l._aovFit, name = fit.data ? fit.data.name : self._topDataset(spec), tag;
            fit.transform.forEach(function(t) {
                var m = self._LAYER_FILTER.exec(t.filter || '');
                if (m) tag = m[1];
            });
            if (self._isContextStyle(l.mark.style)) return;
            var d = drawn[name] = drawn[name] || {name: name, tags: {}, untagged: false, shownTags: {}, shown: false};
            if (tag === undefined) d.untagged = d.shown = true;
            else d.tags[tag] = d.shownTags[tag] = true;
        });
        return (vg.data || []).filter(function(d) { return !d.source && drawn[d.name]; })
            .map(function(d) { return drawn[d.name]; });
    },

    // The rows a plot's CSV download and data preview give, [{label, rows}, ...]:
    // one group per dataset that draws values, a merged dataset's sources apart
    // (`_splitBySource`). A figure that draws no values, such as a plain outline
    // map, gives what it draws. A layer marked as context
    // (`config(data_export=false)`) is given in neither case, so a figure of
    // nothing but context gives no rows; it keeps its place, so the `_sN` of
    // the tables after it do not depend on the mark. With several datasets, a table the page named
    // (`data(rows; name)`, the name `AoV.updateData` fills) is labelled by that
    // name, and the others as a merged dataset's would be, `_s1`, `_s2`, … in
    // layer order, so `layer_labels` reads the same on a faceted figure and on
    // one without facets. A named table also keeps its place as `position`, so
    // a `layer_labels` entry keyed `_s2` still finds it (`_groupHeading`).
    _plotGroups: function(id) {
        var view = this.views[id];
        if (!view) return null;
        var self = this, drawn = this._drawnDatasets(id);
        if (!drawn || !drawn.length) {
            var rows = this._selectFiltered(id, this._plotData(id));
            return rows && this._splitBySource(rows);
        }
        var nonEmpty = function(g) { return g.rows.length > 0; };
        var all = [], values = [];
        drawn.forEach(function(d, i) {
            self._splitBySource(self._selectFiltered(id, self._withoutPads(view.data(d.name)))).forEach(function(g) {
                var group = {label: g.label, rows: g.rows, sources: g.sources, place: i + 1, dataset: d.name};
                if (d.shown || (g.label !== null && d.shownTags[g.label])) all.push(group);
                if (d.untagged || (g.label !== null && d.tags[g.label])) values.push(group);
            });
        });
        var groups = values.filter(nonEmpty);
        if (!groups.length) groups = all.filter(nonEmpty);
        if (!groups.length) return [{label: null, rows: [], sources: []}];
        return groups.map(function(g) {
            var position = '_s' + g.place, given = self._givenTableName(g.dataset);
            // Every name a page can call the table by (`_columnChoice`).
            var names = g.label !== null ? [g.label] : given ? [g.dataset, position] : [position];
            if (g.label !== null || groups.length < 2) return {label: g.label, names: names, rows: g.rows, sources: g.sources};
            return given ? {label: g.dataset, position: position, names: names, rows: g.rows, sources: g.sources} :
                {label: position, names: names, rows: g.rows, sources: g.sources};
        });
    },

    // Whether a dataset's name is one a page gave its table (`data(rows; name)`)
    // rather than one Vega-Lite (`source_0`, `data_1`) or AoV (`aov_…`) gave it.
    // A page cannot give those (`_check_table_name`, src/named_tables.jl).
    // LOCKSTEP: `_RESERVED_TABLE_NAME` (src/named_tables.jl).
    _givenTableName: function(name) {
        return typeof name === 'string' && !/^(source|data)_[0-9]+$/.test(name) && name.indexOf('aov_') !== 0;
    },

    // The words a dataset of `_plotGroups` is headed with, in its "⬇ CSV · …"
    // entry, its file name and the data preview: its `layer_labels` entry,
    // keyed by its label (a table's name, a merged source or `_s1`, `_s2`, …)
    // or, for a named table, by its place too, else the label itself.
    _groupHeading: function(g, labels) {
        if (g.label === null) return null;
        labels = labels || {};
        return labels[g.label] || (g.position && labels[g.position]) || g.label;
    },

    // Split rows by a discriminator column (e.g. "__src" for multi-source layered specs).
    // Returns [{label, rows, sources}, ...]. If no rows have the column, returns
    // [{label: null, rows, sources}]. `sources[i]` is the view's row that
    // `rows[i]` was copied from (the row itself when nothing was dropped), which
    // the figure's marks are drawn from (_tableLink).
    _splitBySource: function(rows, col) {
        col = col || '__src';
        if (!rows || !rows.length) return [{label: null, rows: rows || [], sources: rows || []}];
        var hasCol = rows.some(function(r) { return r && Object.prototype.hasOwnProperty.call(r, col); });
        if (!hasCol) return [{label: null, rows: rows, sources: rows}];
        var groups = {}, sources = {};
        var order = [];
        rows.forEach(function(r) {
            var v = r && r[col];
            var k = v === undefined ? '__none__' : String(v);
            if (!groups[k]) { groups[k] = []; sources[k] = []; order.push(k); }
            // Drop the discriminator from the exported row
            var clean = {};
            for (var f in r) { if (f !== col) clean[f] = r[f]; }
            groups[k].push(clean);
            sources[k].push(r);
        });
        return order.map(function(k) {
            return {label: k === '__none__' ? null : k, rows: groups[k], sources: sources[k]};
        });
    },

    _csvEscape: function(s) {
        s = (s === null || s === undefined) ? '' : String(s);
        return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    },

    // The columns of a table's rows, in the order the rows give them: the first
    // row's keys as they come, then each key a later row adds, where it first
    // appears. ⬇ CSV and "Show data" both list these, so they agree with each
    // other and with the rows the figure was given (a Julia table's column order,
    // `data_to_vl`; rows sent with `updateData` in their keys' order).
    _rowColumns: function(rows) {
        var cols = [], seen = new Set();
        (rows || []).forEach(function(r) {
            if (r && typeof r === 'object') Object.keys(r).forEach(function(k) {
                if (!seen.has(k)) { seen.add(k); cols.push(k); }
            });
        });
        return cols;
    },

    _rowsToCsv: function(rows) {
        if (!rows || !rows.length) return '';
        var cols = this._rowColumns(rows);
        var self = this;
        var header = cols.map(self._csvEscape).join(',');
        var body = rows.map(function(r) {
            return cols.map(function(c) { return self._csvEscape(r[c]); }).join(',');
        }).join('\n');
        return header + '\n' + body;
    },

    _triggerDownload: function(text, filename, mime) {
        var blob = new Blob([text], {type: (mime || 'text/csv') + ';charset=utf-8;'});
        var url = URL.createObjectURL(blob);
        var a = document.createElement('a');
        a.href = url; a.download = filename;
        document.body.appendChild(a); a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    },

    // A caption's download menu (`with_plot_caption`), opening or closing. The
    // browser does both; this keeps the open menu at its button while the
    // page scrolls, and closes it when the focus moves on. It sits below the
    // button, or above it when there is little room below and more above, and
    // scrolls within that room. CSS holds it against the button's right edge,
    // or the viewport's left edge, with no need to measure it (`aov.css`).
    _downloadMenuToggle: function(menu, event) {
        if (menu._aovMenuDone) menu._aovMenuDone();
        if (event.newState !== 'open') return;
        var csv = menu.querySelector('[data-aov-csv]');
        if (csv) this._syncCsvEntries(csv.getAttribute('data-aov-csv'));
        var button = menu.previousElementSibling;
        var place = function() {
            if (!menu.isConnected) { menu._aovMenuDone(); return; }
            var r = button.getBoundingClientRect(), root = document.documentElement;
            var below = root.clientHeight - r.bottom, up = below < 160 && r.top > below;
            menu.style.right = (root.clientWidth - r.right) + 'px';
            menu.style.minWidth = r.width + 'px';
            menu.style.top = up ? 'auto' : (r.bottom + 2) + 'px';
            menu.style.bottom = up ? (root.clientHeight - r.top + 2) + 'px' : 'auto';
            menu.style.maxHeight = Math.max(0, (up ? r.top : below) - 6) + 'px';
        };
        var focusout = function(e) {
            var to = e.relatedTarget;
            if (to && !menu.contains(to) && to !== button) menu.hidePopover();
        };
        place();
        window.addEventListener('scroll', place, true);
        window.addEventListener('resize', place);
        menu.addEventListener('focusout', focusout);
        menu._aovMenuDone = function() {
            window.removeEventListener('scroll', place, true);
            window.removeEventListener('resize', place);
            menu.removeEventListener('focusout', focusout);
            menu._aovMenuDone = null;
        };
    },

    // A captioned figure's ⬇ CSV starts one download per click. When its plot
    // draws several datasets (`_plotGroups`), the menu, or the caption row with
    // `download_menu=false`, holds one "⬇ CSV · <name>" entry per dataset, each
    // giving that dataset's file. One click starting a download per dataset lost
    // files: Chromium drops every download a page starts after the tenth within
    // a second (Blink's kBurstDownloadLimit), and desktop Chrome asks before a
    // second download from one click (snag intermittent-csv-4399311c). The
    // server marks the CSV button `data-aov-csv` (the plot id), with
    // `data-aov-csv-base` and `data-aov-labels`; the entries are rebuilt after
    // each embed and data change and when the menu opens, so a script that
    // clicks them in a closed menu finds them too. An entry carries its
    // dataset's name in `data-aov-csv-part`, and its words without the name in
    // `data-aov-csv-text`, so a saved page rebuilds them the same way.
    _syncCsvEntries: function(id) {
        var self = this;
        var esc = window.CSS && CSS.escape ? CSS.escape(id) : String(id).replace(/["\\]/g, '\\$&');
        var buttons = document.querySelectorAll('button[data-aov-csv="' + esc + '"]');
        if (!buttons.length || !this.views[id]) return;
        var groups = this._plotGroups(id);
        if (!groups) return;
        var parts = groups.length > 1 ? groups.map(function(g) { return g.label; }) : [null];
        var headings = {};
        groups.forEach(function(g) { if (g.label !== null) headings[g.label] = g; });
        var have = [].map.call(buttons, function(b) {
            return b.hasAttribute('data-aov-csv-part') ? b.getAttribute('data-aov-csv-part') : null;
        });
        if (JSON.stringify(have) === JSON.stringify(parts)) return;
        var model = buttons[0];
        var word = model.hasAttribute('data-aov-csv-text') ? model.getAttribute('data-aov-csv-text') : model.textContent;
        var base = model.getAttribute('data-aov-csv-base') || id, labels = {};
        try { labels = JSON.parse(model.getAttribute('data-aov-labels') || '{}'); } catch (e) { /* none */ }
        var args = [id, base, labels].map(function(a) { return JSON.stringify(a); }).join(', ');
        parts.forEach(function(part) {
            var b = model.cloneNode(false);
            b.setAttribute('data-aov-csv-text', word);
            if (part === null) {
                b.removeAttribute('data-aov-csv-part');
                b.textContent = word;
                b.setAttribute('onclick', 'AoV.downloadPlotData(' + args + ')');
            } else {
                b.setAttribute('data-aov-csv-part', part);
                b.textContent = word + ' · ' + self._groupHeading(headings[part], labels);
                b.setAttribute('onclick', 'AoV.downloadPlotData(' + args + ', ' + JSON.stringify(part) + ')');
            }
            model.parentNode.insertBefore(b, model);
            self._nameControl(b, b.textContent);
        });
        [].forEach.call(buttons, function(b) { b.remove(); });
    },

    // Public: download the plot's data as CSV (`_plotGroups`). With `part`, the
    // label of one of its datasets (a table's name, `_s1`, `_s2`, … or a merged
    // dataset's source, as a CSV entry carries it), that dataset's file only;
    // without it, one file per dataset, as before.
    // labels: optional {srcValue: humanLabel} override map.
    downloadPlotData: function(id, filenameBase, labels, part) {
        filenameBase = filenameBase || id;
        labels = labels || {};
        var groups = this._plotGroups(id);
        if (!groups) { console.warn('AoV.downloadPlotData: no data for', id); return; }
        if (part !== undefined && part !== null) {
            var one = groups.filter(function(g) { return g.label === part; })[0];
            if (!one) { console.warn('AoV.downloadPlotData: no dataset', part, 'in', id); return; }
            groups = [one];
        }
        var self = this;
        groups.forEach(function(g) {
            var label = g.label === null ? '' : '_' + self._groupHeading(g, labels).replace(/[^A-Za-z0-9_-]+/g, '_');
            var fname = filenameBase + label + '.csv';
            self._triggerDownload(self._rowsToCsv(g.rows), fname);
        });
    },

    // Public: download the plot as a PNG/SVG image (plotImageURL).
    // `options` as plotImageURL's.
    downloadPlotImage: function(id, format, filenameBase, options) {
        filenameBase = filenameBase || id;
        format = (format || 'png').toLowerCase();
        var view = this.views[id];
        if (!view) { console.warn('AoV.downloadPlotImage: no view for', id); return; }
        return this.plotImageURL(id, format, options).then(function(url) {
            var a = document.createElement('a');
            a.href = url; a.download = filenameBase + '.' + format;
            document.body.appendChild(a); a.click();
            document.body.removeChild(a);
        }).catch(function(err) {
            console.warn('AoV.downloadPlotImage failed:', err);
        });
    },
    // Public: the image the PNG/SVG download saves, as a promise of its URL.
    // A downloaded image is for use outside the page (a document, a slide,
    // print), so by default:
    // - a PNG has 2 pixels per drawn pixel (`options.scale`, any positive
    //   number; an SVG is drawn at 1, as it scales without loss);
    // - a plot on a dark page is drawn in its light look, as on a white
    //   page: black text, Vega's own greys, the light category colours, the
    //   page's font and `--aov-*` look, on white (_lightImageURL).
    //   `options.theme = 'page'` keeps the page's colours instead.
    // A host-themed plot is transparent on screen; its image is painted on
    // the background it is drawn for, so its text stays legible as a file.
    // A plot on a light page, and one drawn without the host theme
    // (`theme=:none`), is its own view's image.
    plotImageURL: function(id, format, options) {
        format = (format || 'png').toLowerCase();
        options = options || {};
        var view = this.views[id];
        if (!view) return Promise.reject(new Error('AoV.plotImageURL: no view for ' + id));
        var scale = options.scale === undefined || options.scale === null ? (format === 'png' ? 2 : 1) : +options.scale;
        if (!(scale > 0)) return Promise.reject(new Error('AoV.plotImageURL: scale must be a positive number, got ' + options.scale));
        if (options.theme !== undefined && options.theme !== 'light' && options.theme !== 'page')
            return Promise.reject(new Error("AoV.plotImageURL: theme must be 'light' or 'page', got " + options.theme));
        if (!(id in this._themeKeys)) return view.toImageURL(format, scale);
        var el = this._els[id];
        if (options.theme !== 'page' && this._darkPage(el)) {
            try { return this._lightImageURL(id, format, scale); } catch (err) { return Promise.reject(err); }
        }
        return this._paintedImageURL(view, this._solidBackground(view.background(), el), format, scale);
    },
    // A plot element whose text colour is light: it sits on a dark page.
    _darkPage: function(el) {
        var c = el && el.isConnected && this._rgba(getComputedStyle(el).color);
        return !!c && this._lightText(c);
    },
    // `view`'s image on `background`, leaving the view as it was.
    _paintedImageURL: function(view, background, format, scale) {
        var prev = view.background();
        view.background(background);
        var restore = function() { view.background(prev); return view.runAsync(); };
        return view.toImageURL(format, scale).then(function(url) {
            return restore().then(function() { return url; });
        }, function(err) { return restore().then(function() { throw err; }); });
    },
    // The image of plot `id` in its light look: a second view, drawn off the
    // page from the same spec as the shown one (embedNow's build, at its
    // size, with its live rows, frame, selections and fit remedies), whose
    // colours come from a hidden child of the plot element that is light:
    // `color-scheme: light` (so a `light-dark()` look resolves light), black
    // text and a white background. It then takes the shown view's signals
    // (a corrected width, a map's zoom, the frame) and selection stores (a
    // zoom or pan, a legend selection), draws the image and is finalized.
    // The plot's own state is not changed.
    _lightImageURL: function(id, format, scale) {
        var self = this, live = this.views[id], again = this._redraws[id], el = this._els[id];
        if (!again) return Promise.reject(new Error('AoV.plotImageURL: no drawing of ' + id + ' to redraw'));
        var look = document.createElement('span');
        look.style.cssText = 'display:none;color-scheme:light;color:#000;background-color:#fff';
        el.appendChild(look);
        var drawing;
        try { drawing = again(look); } finally { look.remove(); }
        var opts = Object.assign({}, this._withViewLog(id, this._withLiveRows(id, drawing.opts, this._gens[id], drawing.spec, true)),
            {renderer: 'none', actions: false, tooltip: false, hover: false});
        // The shown view's signals, and copies of its selection stores
        // (`<param>_store`), which hold a zoom (`grid`) or a legend selection
        // that its signals follow. Not its rows: the drawing has its own.
        var signals = live.getState();
        (function signalsOnly(st) { delete st.data; (st.subcontext || []).forEach(signalsOnly); })(signals);
        var stores = self._selectionState(live);
        return Promise.resolve(vegaEmbed(document.createElement('div'), drawing.spec, opts)).then(function(result) {
            var view = result.view;
            var image = Promise.resolve().then(function() {
                // Exclude generated transient gesture/event signals before
                // restoring state so Vega does not replay empty or stale
                // pointer/wheel deltas (panLog/panLinear on empty anchors, or
                // re-applying an old drag/wheel gesture).
                self._stripExportGestures(signals, self._exportGestureSignals(result.vgSpec), true);
                view.setState(signals);
                view.setState(stores);
                // A run takes these in. setState marks each signal it sets to
                // skip its next evaluation, which would swallow a change made
                // before this run (_carrySignals).
                return view.runAsync();
            }).then(function() {
                self._carrySignals(view, result.vgSpec, signals);
                view.background(self._solidBackground(view.background(), null, 'rgb(255,255,255)'));
                // Sized again, as after the page's own label layout: rows of
                // reference labels add to the height.
                return view.resize().runAsync();
            }).then(function() { return view.toImageURL(format, scale); });
            return image.then(function(url) { result.finalize(); return url; },
                function(err) { result.finalize(); throw err; });
        });
    },
    // Generated transient gesture/event signals that must not be copied into
    // an off-page export view (`_lightImageURL`). Identified structurally from
    // `vgSpec` — never by a loose name match against user signals:
    // - for every compiled Vega-Lite selection `<sel>` proven by a `<sel>_store`
    //   dataset or `<sel>_tuple_fields` signal in `vgSpec`, its generated
    //   translate/zoom anchors and deltas, scale trigger, toggle and
    //   tuple/modify relays (in single views, layers, facets and panels);
    // - Vega-Lite's event-driven `unit`/`facet` pointer-group signals;
    // - AoV's own gesture/event signals (`aov_cell_zoom`, `aov_cell_zoom_reset`,
    //   `aov_cell_zoom_reset_cell`, `aov_legend_press`, `aov_zoom_drag`).
    // Returns `{top, sub}` lookup maps for top-level and nested group scopes.
    _exportGestureSignals: function(vgSpec) {
        var sels = {}, top = {}, sub = {};
        var aovEvents = [this._CELL_ZOOM, this._CELL_ZOOM_RESET, this._CELL_ZOOM_RESET + '_cell',
            this._LEGEND_PRESS, this._AOV_ZOOM + '_drag'];
        var suffixes = ['_translate_anchor', '_translate_delta', '_zoom_anchor', '_zoom_delta',
            '_scale_trigger', '_toggle', '_tuple', '_modify'];
        (function findSels(node) {
            if (!node || typeof node !== 'object') return;
            (node.data || []).forEach(function(d) {
                if (d && typeof d.name === 'string' && /_store$/.test(d.name)) sels[d.name.slice(0, -6)] = true;
            });
            (node.signals || []).forEach(function(s) {
                if (s && typeof s.name === 'string' && /_tuple_fields$/.test(s.name)) sels[s.name.slice(0, -13)] = true;
            });
            (node.marks || []).forEach(function(m) { if (m && m.type === 'group') findSels(m); });
        })(vgSpec);
        var generated = {};
        Object.keys(sels).forEach(function(sel) {
            suffixes.forEach(function(suf) { generated[sel + suf] = true; });
        });
        aovEvents.forEach(function(name) { generated[name] = true; });
        (function collect(node, isTop) {
            if (!node || typeof node !== 'object') return;
            var bag = isTop ? top : sub;
            (node.signals || []).forEach(function(s) {
                if (!s || typeof s.name !== 'string') return;
                if (generated[s.name] || ((s.name === 'unit' || s.name === 'facet') && Array.isArray(s.on) && s.on.length)) {
                    bag[s.name] = true;
                }
            });
            (node.marks || []).forEach(function(m) { if (m && m.type === 'group') collect(m, false); });
        })(vgSpec, true);
        return {top: top, sub: sub};
    },
    _stripExportGestures: function(state, skip, isTop) {
        if (!state || typeof state !== 'object') return;
        delete state.data;
        var bag = isTop ? skip.top : skip.sub;
        if (state.signals) {
            Object.keys(state.signals).forEach(function(name) {
                if (bag[name]) delete state.signals[name];
            });
        }
        var self = this;
        (state.subcontext || []).forEach(function(st) { self._stripExportGestures(st, skip, false); });
    },
    // Vega's setState writes a signal's value without marking it changed,
    // so the operators that read it (a formula, a scale's domain, the
    // view's size) keep what they computed from its first value. Two kinds
    // of signal hold state of the shown view that nothing else carries;
    // each is set again here from `state` (the shown view's getState), as
    // a copy so that Vega sees the change:
    // - a top-level signal that holds only a value (no `update`, `on`,
    //   `init` or `push`): one the runtime or a bound input sets after a
    //   draw, such as the rows of reference labels (_layoutRefLabels), a
    //   legend zoom (_legendZoomApply) or a reader's choice in a widget,
    //   when it differs from its first value. The cell zoom's two counters
    //   and the legend press are events, not state: setting the reset
    //   counter again would clear every cell's zoom.
    // - a facet cell's own zoom (_facetCellZoom): its field signals in the
    //   cell, which no selection store holds. No public call sets a
    //   signal of a cell, so they are reached through the view's runtime
    //   contexts, in the order setState pairs them.
    // Signals that follow events or expressions recompute from these, from
    // the selection stores and from the build.
    _carrySignals: function(view, vgSpec, state) {
        var self = this, top = (vgSpec && vgSpec.signals) || [], values = (state && state.signals) || {};
        var events = [self._CELL_ZOOM, self._CELL_ZOOM_RESET, self._LEGEND_PRESS];
        var copy = function(v) {
            try { return typeof structuredClone === 'function' ? structuredClone(v) : JSON.parse(JSON.stringify(v)); }
            catch (err) { return v; }
        };
        var fail = function(name, err) { (self._console || console).error.call(console, '[image] signal ' + name, err); };
        top.forEach(function(s) {
            if (!s || !(s.name in values) || events.indexOf(s.name) !== -1) return;
            if (s.update !== undefined || s.on || s.init !== undefined || s.push) return;
            try { if (JSON.stringify(values[s.name]) === JSON.stringify(s.value === undefined ? null : s.value)) return; }
            catch (err) { /* not comparable as JSON: set it again */ }
            try { view.signal(s.name, copy(values[s.name])); } catch (err) { fail(s.name, err); }
        });
        var refs = self._zoomFieldSignals(top), fields = [];
        Object.keys(refs).forEach(function(k) { if (fields.indexOf(refs[k]) === -1) fields.push(refs[k]); });
        if (!fields.length || !view._runtime) return;
        (function cells(ctx, st, depth) {
            if (!ctx || !st) return;
            if (depth > 0) fields.forEach(function(name) {
                var op = ctx.signals && ctx.signals[name], value = st.signals && st.signals[name];
                if (!op || value === undefined || value === null) return;
                try { view.update(op, copy(value)); } catch (err) { fail(name, err); }
            });
            (st.subcontext || []).forEach(function(sub, i) { cells(ctx.subcontext && ctx.subcontext[i], sub, depth + 1); });
        })(view._runtime, state, 0);
    },
    // Both light exports and returning viewport plots restore selections.
    // An export supplies signals separately and needs even the empty stores.
    // For scrolling, skip replay for a plot the reader hasn't touched.
    _selectionState: function(view, signals) {
        var self = this, changed = !signals;
        var state = view.getState({signals: signals || vega.falsy, recurse: true,
            data: function(name) { return /_store$/.test(name); }});
        (function copies(st) {
            if (Object.keys(st.signals || {}).length) changed = true;
            Object.keys(st.data || {}).forEach(function(name) {
                st.data[name] = self._storeCopy(st.data[name]);
                if (st.data[name].length) changed = true;
            });
            (st.subcontext || []).forEach(copies);
        })(state);
        return changed ? state : null;
    },
    // A copy of a selection store's tuples for another view: new tuples
    // without Vega's tuple id (a symbol key), so neither view writes onto
    // the other's. Their parts are shared: Vega-Lite's field entries carry
    // accessor functions, which no structured copy takes.
    _storeCopy: function(tuples) {
        return (tuples || []).map(function(t) {
            if (!t || typeof t !== 'object') return t;
            var copy = {};
            Object.keys(t).forEach(function(k) { copy[k] = t[k]; });
            return copy;
        });
    },

    // A same-origin vendored <script src> / <link href> (`data-aov-vendor`,
    // emitted by `vega_head(source=:vendor)`) as a promise of the inline
    // <script> / <style> carrying its bytes, for a self-contained page. The
    // copy keeps its marker, so a saved page exports again like an inline one.
    _inlineVendored: function(el) {
        var url = el.src || el.href, isScript = el.tagName === 'SCRIPT';
        var mark = ' data-aov-vendor="' + el.getAttribute('data-aov-vendor').replace(/"/g, '&quot;') + '"';
        return fetch(url).then(function(r) {
            if (!r.ok) throw new Error('AoV.downloadPlotHtml: ' + url + ' answered HTTP ' + r.status);
            return r.text();
        }).then(function(text) {
            // Inline element text must not spell a closing tag that ends the
            // element early or that a text-substituting proxy keys on — the
            // rule of the Julia side's `_inline_text`: `<\/` reads the same as
            // `</` inside JS and CSS strings, and only `</` before those tag
            // names is rewritten (a bare `</` can be a regex's `<` and its `/`).
            // This runtime is itself inlined, so it never spells such a tag.
            var inline = text.replace(/<\/(?=(?:script|style|head|body|html)\b)/gi, '<\\/');
            return isScript ? '<script' + mark + '>' + inline + '<\/script>'
                : '<style' + mark + '>' + inline + '<\/style>';
        });
    },

    // Public: download THIS card as a standalone .html file — no server
    // round-trip. Clones the card's live DOM (picker + plot + caption +
    // lazy shells), resets live-only UI state on the clone, and prepends
    // a <head> collected from the live document (Vega scripts + AoV
    // runtime + caption CSS), mirroring `to_html(::HTMX.Node)`. Returns a
    // promise that settles once the file is handed to the browser.
    downloadPlotHtml: function(id, filenameBase) {
        filenameBase = filenameBase || id;
        var anchor = this._elOf(id);
        if (!anchor) { console.warn('AoV.downloadPlotHtml: no element for', id); return; }
        var root = anchor.closest('[data-aov-fragment]') || anchor.closest('figure');
        if (!root) { console.warn('AoV.downloadPlotHtml: no card root for', id); return; }
        var clone = root.cloneNode(true);

        // Live-rendered view output: the fresh page re-embeds from the spec.
        var plotEl = clone.querySelector('#' + id);
        if (plotEl) {
            plotEl.innerHTML = '';
            this._dropReadoutInput(plotEl);
        }
        // The plot's font and `--aov-*` look come from page CSS the saved
        // file does not carry: pin them on the saved plot element.
        if (plotEl && id in this._themeKeys) {
            var live = getComputedStyle(anchor);
            this._HOST_LOOK.concat(this._HOST_RANGES).map(function(p) { return p[0]; }).forEach(function(name) {
                var v = live.getPropertyValue(name).trim();
                if (v) plotEl.style.setProperty(name, v);
            });
            var font = JSON.parse(this._themeKeys[id]).font;
            if (font) plotEl.style.setProperty('--aov-font', font);
        }
        // Frame players and ribbon switches: the fresh page's embed builds
        // its own controls.
        clone.querySelectorAll('[data-aov-frame-for], [data-aov-ribbon-view-for], .aov-ribbon-view, [data-aov-intervals-for], .aov-intervals, .aov-zoom-reset').forEach(function(c) { c.remove(); });
        // A download menu's place is set whenever it opens.
        clone.querySelectorAll('.aov-download-menu').forEach(function(m) { m.removeAttribute('style'); });
        // A frame's faded edges follow the saved page's own scroll position,
        // which its embed measures.
        clone.querySelectorAll('[data-aov-continues]').forEach(function(f) { f.removeAttribute('data-aov-continues'); });
        // Lazy data shells: drop rendered bodies; the fresh page re-renders lazily.
        clone.querySelectorAll('.aov-data-raw-body[data-aov-plot-id], .aov-data-pretty-body[data-aov-plot-id]').forEach(function(b) {
            b.innerHTML = '';
        });
        clone.querySelectorAll('[data-aov-rendered]').forEach(function(el) {
            el.removeAttribute('data-aov-rendered');
        });
        // Pretty/Raw toggle: back to the initial Pretty mode.
        clone.querySelectorAll('details.aov-data-preview[data-mode]').forEach(function(d) {
            d.dataset.mode = 'pretty';
            d.querySelectorAll('button[data-view]').forEach(function(btn) {
                if (btn.dataset.view === 'pretty') btn.setAttribute('aria-pressed', 'true');
                else btn.removeAttribute('aria-pressed');
            });
        });
        // Picker: restore the INITIAL pin/disabled/checked state. Pin changes
        // (and URL restore) flip select.disabled, a reflecting IDL attribute,
        // so the clone's attributes may disagree with the authored initial
        // state — read the initial pin from the picker's own inline script.
        var pin0 = null;
        clone.querySelectorAll('script').forEach(function(s) {
            var m = /_aovPin_\w+_current = '([A-Za-z_]+)'/.exec(s.textContent || '');
            if (m) pin0 = m[1];
        });
        if (pin0) {
            clone.querySelectorAll('select[id^="aov-remap-"][id$="-' + id + '"]').forEach(function(sel) {
                var ch = sel.id.slice('aov-remap-'.length, sel.id.length - id.length - 1);
                var radio = clone.querySelector('input[name="aov-pin-' + id + '"][value="' + ch + '"]');
                // Fixed channels keep their authored disabled select (their radio
                // is disabled too and _aovPin never touches radios); x/y/off radios
                // are disabled without disabling their selects.
                var fixedCh = radio && radio.disabled && ch !== 'x' && ch !== 'y' && ch !== 'off';
                if (ch === pin0 || fixedCh) sel.setAttribute('disabled', 'disabled');
                else sel.removeAttribute('disabled');
            });
            clone.querySelectorAll('input[name="aov-pin-' + id + '"]').forEach(function(r) {
                if (r.value === pin0) r.setAttribute('checked', 'checked');
                else r.removeAttribute('checked');
            });
        }

        // <head> pieces, in document order: the same Vega scripts, runtime,
        // page settings and caption CSS/JS the live page runs. CDN tags stay
        // tags; vendored files (`data-aov-vendor`) end up inline — fetched
        // when loaded by URL — so the saved file needs neither this server
        // nor a CDN.
        var self = this;
        var headParts = [];
        document.querySelectorAll('script, style, link[data-aov-vendor]').forEach(function(s) {
            if (s.hasAttribute('data-aov-vendor')) {
                // Vendored by URL: fetch the bytes; already inline: copy as is.
                headParts.push(s.hasAttribute('src') || s.hasAttribute('href') ? self._inlineVendored(s) : s.outerHTML);
            } else if (s.tagName === 'SCRIPT' && s.hasAttribute('src')) {
                if (/\/vega(-lite|-embed)?@/.test(s.getAttribute('src') || '')) headParts.push(s.outerHTML);
            } else if (s.tagName === 'SCRIPT') {
                var t = s.textContent || '';
                if (t.indexOf('window.AoV = window.AoV ||') !== -1 ||
                    t.indexOf('window.AoV = Object.assign(window.AoV') !== -1 ||
                    t.indexOf('function sortTable(') !== -1) {
                    headParts.push(s.outerHTML);
                }
            } else {
                // The caption's CSS, and HTMXObjects' table CSS, which lights
                // a "Show data" row while its mark is hovered (_tableLink).
                var c = s.textContent || '';
                if (c.indexOf('aov-data-preview') !== -1 || c.indexOf('caption-actions') !== -1 ||
                    c.indexOf('table[data-htmxo-link]') !== -1) {
                    headParts.push(s.outerHTML);
                }
            }
        });

        // The data URLs the plot loaded, written into the card after the runtime.
        headParts.push(self._preloadScript(id));

        var text = this._texts(anchor);
        var title = text('untitled');
        var capTitle = clone.querySelector('figcaption .caption-header strong');
        if (capTitle && capTitle.textContent) title = capTitle.textContent;
        else if (document.title) title = document.title;
        title = title.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

        return Promise.all(headParts).then(function(parts) {
            var lang = text('lang').replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
            var page = '<!DOCTYPE html>\n<html lang="' + lang + '">\n<head>\n<meta charset="utf-8">\n' +
                '<title>' + title + '<\/title>\n' +
                '<style>body{font-family:system-ui,sans-serif;margin:1rem}<\/style>\n' +
                parts.join('\n') + '\n<\/head>\n<body>\n' +
                clone.outerHTML + '\n<\/body>\n<\/html>\n';
            self._triggerDownload(page, filenameBase + '.html', 'text/html');
        });
    },

    // The words AoV writes into a plot's chrome, as `text(name, values)`. A
    // captioned plot's figure carries non-English texts as `data-aov-texts`
    // (`plot_texts`, src/plot_texts.jl); without that attribute they are
    // English. LOCKSTEP: `_TEXTS_EN` is the English set of
    // `_RUNTIME_TEXT_NAMES` in src/plot_texts.jl; test/plot_texts.jl pins them.
    _TEXTS_EN: {"render_error": "Plot could not be rendered", "no_data": "(no data available)", "no_summary": "(no summary data available)", "median": "Median", "mean": "Mean", "interval": "{point} ({width} credible interval)", "lower": "{width} lower", "upper": "{width} upper", "value": "value", "untitled": "AoV plot", "lang": "en", "play": "Play", "pause": "Pause", "ribbons": "Ribbons", "intervals": "Intervals", "ribbon_view": "Drawing", "overlap": "Bands overlap {score} of the y range", "overlap_auto": "Bands overlap {score} of the y range; intervals above {threshold}", "show_intervals": "Show intervals", "scrollable": "Scrollable plot", "scrollable_table": "Scrollable table", "reset_zoom": "Reset zoom", "select_hint": "Click an item to show it here", "no_server": "In the live app, a selection in this plot updates the page from its server. This page has no server: a selection here changes only the plot.", "table_rows": "Rows {from}–{to} of {total}", "table_pages": "Table pages", "previous_page": "Previous", "next_page": "Next", "table_page": "Page {page}", "table_sorts_all": "A click on a column heading sorts all {total} rows.", "table_csv": "{csv} holds every row.", "readout_keys": "The left and right arrow keys read out the values"},
    _texts: function(el) {
        var host = el && el.closest ? el.closest('[data-aov-texts]') : null;
        var texts = host ? JSON.parse(host.dataset.aovTexts) : {};
        var en = this._TEXTS_EN;
        return function(name, values) {
            var t = texts[name] !== undefined ? texts[name] : en[name];
            return t.replace(/\{([A-Za-z_]+)\}/g, function(m, k) {
                return values && values[k] !== undefined ? String(values[k]) : m;
            });
        };
    },

    // --- A data table reads like its figure ---
    // "Show data" and "Show summary" head a column with the label the figure
    // gives it, and write numbers in the figure's locale, rounded for reading
    // (snag show-data-tables-17203faa, design decision `0pu1l34`). The exact
    // value stays in the cell, for sorting, and in ⬇ CSV, which keeps the
    // data's column names. All of it is read off the spec the plot is drawn
    // from, so a channel pick and `update_spec` change the tables too.

    // What the tables of plot `id` need of its figure.
    _tableFigure: function(id) {
        var view = this.views[id], cur = this._cur[id], spec = (cur && cur.spec) || this._origSpecs[id];
        var loc = view && view.locale ? view.locale() : null, made = {};
        return {view: view, loc: loc, facts: this._columnFacts(spec), meta: (spec && spec._aovSummary) || {},
            words: this._compactWords(spec),
            fmt: function(f) {
                return made[f] || (made[f] = loc && loc.format ? loc.format(f) : function(v) { return String(v); });
            }};
    },

    // The columns AoV computes for a summary of raw draws.
    _COMPUTED_COLUMN: /^(?:__point__|__median__|(lo|hi)_(\d+(?:_\d+)?)_)$/,

    // What a Vega-Lite spec says about its data's columns, by column name:
    // `titles` (the label of a channel that shows the column), `tips` (its row
    // in a tooltip), `axes` (the title of that channel's axis, legend or
    // header), `types` (the channel types it has), `orders` (the order of its
    // values, `_statedOrder`, an axis' before another channel's) and `drawn` (the
    // columns a channel, a facet, a tooltip or a panel's axis title shows, also
    // through a computed column). `value` is the label of a summary's estimate, which
    // an interval mark carries on its lower bound: such a channel, paired with
    // an unlabelled `x2`/`y2`, names the interval and not the bound's column.
    // LOCKSTEP: `_column_facts` (src/plot_summary_table.jl).
    _columnFacts: function(spec) {
        var self = this, map = function() { return Object.create(null); };
        var facts = {titles: map(), tips: map(), axes: map(), types: map(), orders: map(), drawn: map(), value: null};
        var axisOrders = map();
        var lower = map(), transforms = [];
        (((spec || {})._aovSummary || {}).bands || []).forEach(function(b) { lower[b[0]] = 1; });
        var words = function(t) {
            if (Array.isArray(t)) t = t.join(' ');
            return typeof t === 'string' && t.trim() ? t : null;
        };
        var note = function(into, name, t) {
            t = words(t);
            if (t !== null && t !== name && into[name] === undefined) into[name] = t;
        };
        var channel = function(enc, ch, def) {
            if (!def || typeof def !== 'object') return;
            [].concat(def.condition || []).forEach(function(c) { channel({}, ch, c); });
            if (typeof def.field !== 'string') return;
            var name = self._fieldName(def.field), pair = enc[ch + '2'];
            facts.drawn[name] = 1;
            if (def.type) (facts.types[name] || (facts.types[name] = {}))[def.type] = 1;
            // An aggregate's label names the statistic, not the column.
            if (def.aggregate) return;
            var order = self._statedOrder(def), orders = ch === 'x' || ch === 'y' ? axisOrders : facts.orders;
            if (order && !orders[name]) orders[name] = order;
            if (pair && typeof pair.field === 'string' && words(pair.title) === null) {
                var bound = lower[name] || self._COMPUTED_COLUMN.test(name);
                if (bound && facts.value === null) facts.value = words(def.title);
                return;
            }
            note(facts.titles, name, def.title);
            ['axis', 'legend', 'header'].forEach(function(k) { if (def[k]) note(facts.axes, name, def[k].title); });
        };
        (function visit(view) {
            if (!view || typeof view !== 'object') return;
            var facet = view.facet, enc = view.encoding || {};
            if (facet && typeof facet.field === 'string') channel({}, 'facet', facet);
            else if (facet) Object.keys(facet).sort().forEach(function(k) { channel({}, k, facet[k]); });
            Object.keys(enc).sort().forEach(function(ch) {
                if (ch !== 'tooltip') { channel(enc, ch, enc[ch]); return; }
                [].concat(enc[ch] || []).forEach(function(t) {
                    if (!t || typeof t.field !== 'string') return;
                    var name = self._fieldName(t.field);
                    facts.drawn[name] = 1;
                    if (!t.aggregate) note(facts.tips, name, t.title);
                });
            });
            if (Array.isArray(view.transform)) transforms = transforms.concat(view.transform);
            ['layer', 'spec', 'hconcat', 'vconcat', 'concat'].forEach(function(k) { [].concat(view[k] || []).forEach(visit); });
        })(spec);
        // Panels with a y scale each are a sequence of views (`_panel_order`, src/to_vegalite.jl).
        var panelOrder = ((spec || {})._aov || {}).panelOrder || {};
        Object.keys(panelOrder).forEach(function(n) { if (!facts.orders[n]) facts.orders[n] = {list: panelOrder[n]}; });
        Object.assign(facts.orders, axisOrders);
        var panels = ((spec || {})._aov || {}).panelLabels || {};
        Object.keys(panels).forEach(function(ch) { if (panels[ch].field) facts.drawn[panels[ch].field] = 1; });
        // A drawn column a transform computes shows the columns it reads.
        var parts = transforms.map(function(t) { return self._transformColumns(t); });
        for (var more = true; more;) {
            more = false;
            parts.forEach(function(p) {
                if (!p.as.some(function(n) { return facts.drawn[n]; })) return;
                p.reads.forEach(function(n) { if (!facts.drawn[n]) { facts.drawn[n] = 1; more = true; } });
            });
        }
        return facts;
    },
    // The order a categorical channel states for its column, as Vega-Lite reads
    // it, or null when it is drawn ascending: {list} (a scale's values, which come
    // before `sort`, or a `sort` list), {own: true} (`"sort": null`, the rows' own
    // order), {descending: true}, or that and {field, op} for a measure.
    // LOCKSTEP: `_stated_order` (src/plot_summary_table.jl).
    _statedOrder: function(def) {
        if (def.type === 'quantitative' || def.type === 'temporal') return null;
        var domain = def.scale && def.scale.domain, sort = def.sort;
        if (Array.isArray(domain)) return {list: domain};
        if (sort === null) return {own: true};
        if (Array.isArray(sort)) return {list: sort};
        if (sort === 'descending') return {descending: true};
        var op = sort && typeof sort.field === 'string' ? sort.op || 'min' : null;
        return ['min', 'max', 'sum', 'mean', 'average', 'median'].indexOf(op) === -1 ? null :
            {field: this._fieldName(sort.field), op: op, descending: sort.order === 'descending'};
    },
    // The place of each of `rows` in such an order of column `c`. Values the order
    // does not list follow those it does, in the rows' order, as in the chart.
    // LOCKSTEP: `_summary_places` (src/plot_summary_table.jl).
    _statedPlaces: function(order, rows, c) {
        var self = this, key = JSON.stringify, sign = order.descending ? -1 : 1, seen = new Map();
        rows.forEach(function(r) {
            var v = r[c], m = order.field && r[order.field];
            if (v === null || v === undefined) return;
            if (!seen.has(key(v))) seen.set(key(v), {value: v, ms: []});
            if (typeof m === 'number' && isFinite(m)) seen.get(key(v)).ms.push(m);
        });
        var present = Array.from(seen.values()), listed = present.slice();
        var value = function(f) { return f.value; };
        if (order.field) {
            listed = listed.filter(function(f) { return f.ms.length; });
            listed.forEach(function(f) { f.by = self._measure(order.op, f.ms); });
            listed.sort(function(a, b) { return sign * (a.by - b.by); });
        } else if (order.descending) listed.sort(function(a, b) { return -self._compareKeys(a.value, b.value); });
        var place = new Map();
        (order.list || listed.map(value)).concat(present.map(value)).forEach(function(v) {
            if (!place.has(key(v))) place.set(key(v), place.size);
        });
        return rows.map(function(r) { return place.get(key(r[c])); });
    },
    _measure: function(op, xs) {
        if (op === 'min' || op === 'max') return xs.reduce(function(a, b) { return Math[op](a, b); });
        if (op === 'median') {
            var s = xs.slice().sort(function(a, b) { return a - b; }), h = s.length >> 1;
            return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
        }
        var sum = xs.reduce(function(a, b) { return a + b; });
        return op === 'sum' ? sum : sum / xs.length;
    },
    // Two keys of a summary: numbers by value, anything else by its text.
    // LOCKSTEP: `_summary_compare` (src/plot_summary_table.jl).
    _compareKeys: function(x, y) {
        if (typeof x !== 'number' || typeof y !== 'number') { x = String(x); y = String(y); }
        return x === y ? 0 : x < y ? -1 : 1;
    },
    // The columns a transform writes (`as`) and those it reads: its `field`s
    // and the `datum` columns of its expressions.
    _transformColumns: function(t) {
        var self = this, out = {as: [], reads: []};
        (function walk(x, key) {
            if (Array.isArray(x)) { x.forEach(function(e) { walk(e, key); }); return; }
            if (x && typeof x === 'object') { Object.keys(x).forEach(function(k) { walk(x[k], k); }); return; }
            if (typeof x !== 'string') return;
            if (key === 'as') out.as.push(x);
            else if (key === 'field') out.reads.push(self._fieldName(x));
            else x.replace(/\bdatum(?:\.([A-Za-z_$][\w$]*)|\["((?:[^"\\]|\\.)*)"\]|\['((?:[^'\\]|\\.)*)'\])/g, function(m, dot, dq, sq) {
                out.reads.push(dot !== undefined ? dot : (dq !== undefined ? dq : sq).replace(/\\(.)/g, '$1'));
            });
        })(t, null);
        return out;
    },

    // The headings of a table's columns, each {name, given, title, tip, axis}:
    // the label the page gave it (`table_columns`), else the figure's, the
    // tooltip's or the axis', else its name. Two columns that would read alike
    // take their tooltip's label, then their name: `Miete (alt)`, `Miete (neu)`.
    // LOCKSTEP: `_distinct_headings` (src/plot_summary_table.jl).
    _distinctHeadings: function(cols) {
        var heads = cols.map(function(c) { return c.given || c.title || c.tip || c.axis || c.name; });
        [function(c, h) { return c.tip || h; },
         function(c, h) { return h === c.name ? h : h + ' (' + c.name + ')'; }].forEach(function(other) {
            var n = new Map();
            heads.forEach(function(h) { n.set(h, (n.get(h) || 0) + 1); });
            heads = heads.map(function(h, i) { return cols[i].given || n.get(h) < 2 ? h : other(cols[i], h); });
        });
        return heads;
    },
    // The heading of each raw column, `cols` as `_chosenColumns` gives them.
    // The columns AoV computed read "Median", "95% lower", "95% upper".
    _rawHeadings: function(fig, cols, text) {
        var self = this, facts = fig.facts;
        return this._distinctHeadings(cols.map(function(c) {
            var m = self._COMPUTED_COLUMN.exec(c.name);
            var own = !m ? null : !m[1] ? text(c.name === '__point__' && fig.meta.point === 'mean' ? 'mean' : 'median') :
                text(m[1] === 'lo' ? 'lower' : 'upper', {width: Math.round(parseFloat(m[2].replace('_', '.')) * 100) + '%'});
            var title = own || facts.titles[c.name] || (c.name === fig.meta.point_col ? facts.value : null);
            return {name: c.name, given: c.given, title: title, tip: facts.tips[c.name], axis: facts.axes[c.name]};
        }));
    },

    // The columns a page lists for table `g` (`with_plot_caption(…;
    // table_columns)`), as [[name, label or null], …]: `columns` itself, or its
    // entry under one of the table's names. null without a list.
    _columnChoice: function(columns, g) {
        if (!columns || Array.isArray(columns)) return columns || null;
        var name = (g.names || [g.label]).filter(function(n) { return n !== null && columns[n]; })[0];
        return name === undefined ? null : columns[name];
    },
    // Those of `choice` the table has, as [{name, given}], in the list's order.
    // `value`, the name of the column AoV summarised, stands for the columns it
    // computed from it. null when the table has none of them: a figure of
    // several tables can take one list, and a table it does not mention keeps
    // its own columns.
    _chosenColumns: function(choice, names, value) {
        if (!choice) return null;
        var self = this, out = [], seen = Object.create(null);
        var add = function(name, given) { if (!seen[name]) { seen[name] = 1; out.push({name: name, given: given || null}); } };
        choice.forEach(function(c) {
            if (names.indexOf(c[0]) !== -1) add(c[0], c[1]);
            else if (c[0] === value) names.forEach(function(n) { if (self._COMPUTED_COLUMN.test(n)) add(n); });
        });
        return out.length ? out : null;
    },
    // A listed name that no table of the figure has is said once in the
    // console. Julia refuses it where it holds the rows (`_check_table_columns`,
    // ext/AlgebraOfVegaHTMXObjectsExt.jl); this covers rows it never saw.
    _columnWarnings: {},
    _warnColumns: function(id, columns, groups, fig) {
        var self = this, names = [], tables = [];
        if (!columns) return;
        groups.forEach(function(g) { names = names.concat(self._rowColumns(g.rows)); tables = tables.concat(g.names || []); });
        if (!names.length) return;
        var warn = function(what) {
            var key = id + ': ' + what;
            if (!self._columnWarnings[key]) { self._columnWarnings[key] = 1; console.warn('AoV: `table_columns` of ' + key); }
        };
        var lists = Array.isArray(columns) ? [columns] : Object.keys(columns).map(function(k) {
            if (tables.length && tables.indexOf(k) === -1) warn('the figure has no table "' + k + '"');
            return columns[k];
        });
        lists.forEach(function(l) {
            l.forEach(function(c) {
                if (names.indexOf(c[0]) === -1 && c[0] !== fig.meta.value_label) warn('no table has a column "' + c[0] + '"');
            });
        });
    },

    // How the cells of a table read: `heads`, one per column; `text(row,
    // column)`, what the cell shows; `value(row, column)`, the exact value it
    // is sorted by. A summary's estimate column (`own.estimate`) shows the
    // text its rows hold and sorts by the estimate, `own.of(row)`; `own.exact`
    // holds the texts of its numeric keys (`_distinctNumbers`).
    _tableLook: function(fig, heads, own) {
        var self = this;
        own = own || {exact: {}};
        return {
            heads: heads,
            estimate: own.estimate,
            text: function(r, c) {
                var v = r[c];
                if (c === own.estimate) return v;
                var t = typeof v === 'number' && own.exact[c] && own.exact[c].get(v);
                return t || self._tableText(fig, c, v);
            },
            value: function(r, c) {
                var v = c === own.estimate ? own.of(r) : r[c];
                return v instanceof Date ? +v : v;
            }
        };
    },
    _tableText: function(fig, name, v) {
        if (v === null || v === undefined) return '';
        var types = fig.facts.types[name] || {};
        if (v instanceof Date || (typeof v === 'number' && types.temporal)) {
            return isFinite(+v) ? this._readoutTimeText(fig.loc, +v, +v % 864e5 === 0) : '';
        }
        return typeof v === 'number' && isFinite(v) ? this._tableNumber(fig.fmt, v, 4, this._isCode(types)) : String(v);
    },
    // Whether a column's numbers name things (a category axis, a colour per
    // region code) rather than measure them.
    _isCode: function(types) { return !!(types.nominal || types.ordinal) && !types.quantitative; },
    // A number in a table: at `p` significant digits that never cut a whole
    // unit, a plain value as the readout writes it (`_readoutNumber`), grouped
    // from 10,000 on, so that a year reads `2015`: `8,211`, `1.234.567`. A code
    // is not grouped.
    /* standalone */ _tableNumber: function(fmt, v, p, code) {
        var a = Math.abs(v), power = a >= 1e16 || (a > 0 && a < 1e-4) ? this._powerText(fmt, v, p) : null;
        if (power) return power;
        var whole = a < 1 ? 0 : Math.floor(Math.log(a) / Math.LN10 + 1e-12) + 1;
        return fmt((a >= 9999.5 && !code ? ',' : '') + '.' + Math.max(p, whole) + '~r')(v);
    } /* end standalone */,
    // A number of a tooltip row no one gave a `format`, as the readout and the
    // tables under a figure write a plain value (decision `0n8bisj`): a whole
    // number exactly, any other at four significant digits, from 10,000 on in
    // its unit (`22.43k`). Grouped from 10,000 on, so that a year reads `2015`.
    // What is no number reads as Vega's `format` writes it.
    /* standalone */ _tooltipNumber: function(loc, v, words) {
        if (v === null) return 'null';
        var fmt = function(spec) { return loc.format(spec); };
        var x = typeof v === 'string' && v.trim() !== '' ? +v : v;
        if (typeof x !== 'number' || !isFinite(x)) return fmt('')(v);
        var a = Math.abs(x);
        return a >= 9999.5 && a < 1e15 && !Number.isInteger(x) ? this._loneText(fmt, x, false, words) :
            this._tableNumber(fmt, x, 4, false);
    } /* end standalone */,
    // The compile patch that writes them: Vega-Lite formats a quantitative
    // tooltip row without a format as `format(datum["y"], "")`, up to twelve
    // significant digits (`68.8924938596`), and the mark's description for
    // screen readers alike. No d3 format states the rule above, so each such
    // call becomes `aovNumber(datum["y"], words)`. A row's own `format`, and
    // `config.tooltipFormat` or `config.numberFormat`, are not empty and stay.
    // So do the edges of a bin, `format(…, "") + " – " + format(…, "")`: they
    // are exact, and rounding could make two of them read alike.
    /* standalone */ _tooltipNumbersPatch: function(vg, words) {
        if (typeof vega === 'undefined' || !vega.expressionFunction) return vg;
        var self = this, tail = ', ' + JSON.stringify(words || null) + ')', dash = '" \u2013 "';
        if (!vega.expressionFunction('aovNumber')) {
            vega.expressionFunction('aovNumber', function(v, w) { return self._tooltipNumber(this.context.dataflow.locale(), v, w); });
        }
        // Copies the expression, whole string literals at a time, and rewrites
        // each `format(…, "")` as its parenthesis closes.
        var rounded = function(text) {
            var out = '', open = [], comma = -1, m;
            for (var i = 0; i < text.length; i++) {
                var c = text[i];
                if (c === '"' || c === "'") {
                    m = (c === '"' ? /^"(?:[^"\\]|\\.)*"/ : /^'(?:[^'\\]|\\.)*'/).exec(text.slice(i));
                    if (!m) return text;
                    out += m[0];
                    i += m[0].length - 1;
                    continue;
                }
                if (c === '(') open.push(/(^|[^\w$.])format$/.test(out.slice(-7)) ? out.length : -1);
                if (c === ',') comma = out.length;
                if (c === ')') {
                    var at = open.pop();
                    if (at >= 0 && comma > at && out.slice(comma + 1).trim() === '""') {
                        var before = out.slice(0, at - 6);
                        var edge = /\+\s*$/.test(before) && before.replace(/\s*\+\s*$/, '').slice(-dash.length) === dash ||
                            text.slice(i + 1).replace(/^\s*\+\s*/, '').indexOf(dash) === 0;
                        if (!edge) { out = before + 'aovNumber(' + out.slice(at + 1, comma) + tail; continue; }
                    }
                }
                out += c;
            }
            return out;
        };
        (function walk(group) {
            (group.marks || []).forEach(function(m) {
                Object.keys(m.encode || {}).forEach(function(set) {
                    ['tooltip', 'description'].forEach(function(channel) {
                        [].concat(m.encode[set][channel] || []).forEach(function(rule) {
                            if (typeof rule.signal === 'string') rule.signal = rounded(rule.signal);
                        });
                    });
                });
                walk(m);
            });
        })(vg);
        return vg;
    } /* end standalone */,
    // The texts of a summary's numeric key column, value → text: four
    // significant digits, and as many more as it takes where two different
    // keys would read alike.
    _distinctNumbers: function(fmt, values, code) {
        var self = this, texts = new Map();
        var left = Array.from(new Set(values.filter(function(v) { return typeof v === 'number' && isFinite(v); })));
        for (var p = 4; left.length && p <= 17; p++) {
            var alike = new Map();
            left.forEach(function(v) {
                var t = self._tableNumber(fmt, v, p, code);
                texts.set(v, t);
                if (!alike.has(t)) alike.set(t, []);
                alike.get(t).push(v);
            });
            left = [];
            alike.forEach(function(vs) { if (vs.length > 1) left = left.concat(vs); });
        }
        return texts;
    },

    // A table's heading, above it: `_groupHeading`. A figure's only table
    // needs none, so a merged dataset's own `_s1` is not shown there.
    _addTableHeading: function(container, groups, g, labels) {
        var own = groups.length === 1 && /^_s\d+$/.test(g.label || '') && !labels[g.label];
        if (g.label === null || own) return;
        var h = document.createElement('h6');
        h.textContent = this._groupHeading(g, labels);
        h.style.margin = '0.5rem 0 0.25rem';
        container.appendChild(h);
    },
    // The rows of one dataset of `_plotGroups` as a table: every column in the
    // rows' order, or those the page lists.
    _rawTable: function(id, g, fig, columns, host, text) {
        var names = this._rowColumns(g.rows);
        var cols = this._chosenColumns(this._columnChoice(columns, g), names, fig.meta.value_label) ||
            names.map(function(n) { return {name: n, given: null}; });
        return this._buildSortableTable(g.rows, cols.map(function(c) { return c.name; }), host,
            this._tableLink(id, g.rows, g.sources), this._tableLook(fig, this._rawHeadings(fig, cols, text)));
    },

    // Public: render the plot's data as sortable HTML table(s) into `container`.
    // Builds lazily — call from the <details> "toggle" event. `labels` heads
    // the datasets of a figure with several; `columns` chooses and labels the
    // columns (`_columnChoice`).
    showPlotData: function(id, container, labels, columns) {
        labels = labels || {};
        if (container.dataset.aovRendered === '1') return;
        var groups = this._plotGroups(id);
        if (!groups) { container.textContent = this._texts(container)('no_data'); container.dataset.aovRendered = '1'; return; }
        container.innerHTML = '';
        var self = this, fig = this._tableFigure(id), text = this._texts(container);
        groups.forEach(function(g) {
            self._addTableHeading(container, groups, g, labels);
            container.appendChild(self._rawTable(id, g, fig, columns, container, text));
        });
        this._warnColumns(id, columns, groups, fig);
        this._frameTables(container);
        container.dataset.aovRendered = '1';
    },

    // A table wider or longer than its place scrolls in a frame of its own
    // (aov.css), so the page keeps its width and whatever sits beside the
    // figure stays where it is. Each table has its own frame, so a heading above
    // it stays in view. A table that is already in a frame (a saved page) is
    // only watched. The frame takes the focus while it scrolls, because a
    // table's cells do not (see _syncScrollFrame).
    _frameTables: function(root) {
        var self = this;
        root.querySelectorAll('table').forEach(function(table) {
            var frame = table.closest('.aov-table-frame');
            if (!frame) {
                frame = document.createElement('div');
                frame.className = 'aov-table-frame';
                table.parentNode.insertBefore(frame, table);
                frame.appendChild(table);
            }
            self._watchTableFrame(frame, table);
        });
    },
    // A container that changes width, or a table that does (a late font, a
    // shown pane), starts or stops the scrolling. One observer serves every
    // frame, and a frame that leaves the page leaves it too.
    _watchTableFrame: function(frame, table) {
        var self = this;
        if (window.ResizeObserver) {
            if (!self._tableFrameObserver) {
                self._tableFrameObserver = new ResizeObserver(function(entries) {
                    entries.forEach(function(entry) {
                        var watched = entry.target.closest('.aov-table-frame');
                        if (watched) self._syncTableFrame(watched);
                    });
                });
            }
            self._tableFrameObserver.observe(frame);
            self._tableFrameObserver.observe(table);
        }
        self._syncTableFrame(frame);
    },
    _syncTableFrame: function(frame) {
        var self = this;
        this._syncFrameStop(frame, function() {
            var word = self._texts(frame)('scrollable_table'), title = self._captionTitle(frame);
            return title ? word + ': ' + title : word;
        });
    },

    // A data table of up to this many rows is built whole; a longer one shows
    // them a page at a time (`_pagedTable`).
    _TABLE_PAGE: 1000,

    // The rows as a table, sortable by a click on a column heading. Without
    // `cols`, its columns are the rows' own, in their order (`_rowColumns`), as
    // ⬇ CSV lists them. `host` is the element the table goes into, for the words
    // of a paged table's pager (`_texts`); without it they are English. `link`
    // ({group, keys}, _tableLink) joins the table to a link group: a row's key
    // is `keys.get(row)`. `look` (_tableLook) says how the headings and cells
    // read; without it they are the column names and the values.
    _buildSortableTable: function(rows, cols, host, link, look) {
        var table = document.createElement('table');
        table.className = 'striped';
        table.setAttribute('role', 'grid');
        if (!rows || !rows.length) {
            table.innerHTML = '<tbody><tr><td>(empty)</td></tr></tbody>';
            return table;
        }
        if (!cols) cols = this._rowColumns(rows);
        var keys = link ? link.keys : null;
        if (link) table.dataset.htmxoLink = link.group;
        if (rows.length > this._TABLE_PAGE) return this._pagedTable(table, rows, cols, host, keys, look);
        table.appendChild(this._tableHead(cols, function(i, th) {
            if (typeof window.sortTable === 'function') window.sortTable(i, th);
        }, look));
        table.appendChild(this._tableBody(rows, cols, keys, look));
        this._linkShown(table);
        return table;
    },
    _tableHead: function(cols, sort, look) {
        var thead = document.createElement('thead');
        var trh = document.createElement('tr');
        cols.forEach(function(c, i) {
            var th = document.createElement('th');
            th.textContent = look ? look.heads[i] : c;
            th.style.cursor = 'pointer';
            th.onclick = function() { sort(i, th); };
            trh.appendChild(th);
        });
        thead.appendChild(trh);
        return thead;
    },
    // A cell that shows a number as the figure writes it carries the exact one in
    // `data-sort-value`, which HTMXObjects' `sortTable` reads: `−0,078` and
    // `1.234.567` do not read as numbers.
    _tableBody: function(rows, cols, keys, look) {
        var tbody = document.createElement('tbody');
        rows.forEach(function(r) {
            var tr = document.createElement('tr');
            var key = keys ? keys.get(r) : undefined;
            if (key !== undefined) tr.dataset.htmxoLinkKey = key;
            cols.forEach(function(c) {
                var td = document.createElement('td');
                var v = look ? look.value(r, c) : r[c], none = v === null || v === undefined;
                td.textContent = look ? look.text(r, c) : none ? '' : String(v);
                if (look && (typeof v === 'number' || c === look.estimate)) td.dataset.sortValue = none ? '' : String(v);
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
        return tbody;
    },

    // A table of more than `_TABLE_PAGE` rows: building a row per data row
    // took a 120,802-row map's tab from 0.4 to 7.1 GiB and 20 s (snag
    // large-captioned-ce633d40). The rows stay a JavaScript array, and the
    // table holds one page of them, with a pager above and below it. A click
    // on a column heading sorts the whole array, in the order HTMXObjects'
    // `sortTable` gives a table it holds whole (`_sortPages`), and shows the
    // first page. The table goes into its scroll frame as any other
    // (`_frameTables`); the pagers stay outside it, in reach. The pages
    // state lives on the wrapper (`_aovPages`): a saved page (⬇ HTML) drops
    // the rendered preview and builds it again.
    _pagedTable: function(table, rows, cols, host, keys, look) {
        var self = this, wrap = document.createElement('div');
        wrap.className = 'aov-table-pages';
        var text = this._texts(host), lang = text('lang');
        var figure = host && host.closest ? host.closest('figure') : null;
        var csv = figure && figure.querySelector('button[data-aov-csv]');
        // `rows` belongs to the caller: sorting works on a copy.
        wrap._aovPages = {rows: rows, view: rows.slice(), cols: cols, keys: keys || null, look: look || null, page: 0, text: text,
            number: function(n) { return Number(n).toLocaleString(lang); }};
        table.appendChild(this._tableHead(cols, function(i, th) { self._sortPages(wrap, i, th); }, look));
        table.appendChild(document.createElement('tbody'));
        var pager = function(live) {
            var nav = document.createElement('nav');
            nav.className = 'aov-table-pager';
            nav.setAttribute('aria-label', text('table_pages'));
            nav.addEventListener('click', function(e) {
                var b = e.target.closest('button[data-aov-page]');
                if (b && !b.disabled) self._turnPage(wrap, b);
            });
            if (live) nav.dataset.aovLive = '1';
            return nav;
        };
        var note = document.createElement('p');
        note.className = 'aov-table-pages-note';
        var total = wrap._aovPages.number(rows.length);
        note.textContent = text('table_sorts_all', {total: total}) + (csv ?
            ' ' + text('table_csv', {csv: csv.getAttribute('data-aov-csv-text') || csv.textContent}) : '');
        wrap.appendChild(pager(true));
        wrap.appendChild(table);
        wrap.appendChild(note);
        wrap.appendChild(pager(false));
        this._showPage(wrap);
        return wrap;
    },
    // Fills the table with the current page and both pagers with the pages:
    // the first and the last, two either side of the current one, and "…"
    // for the rest. The frame scrolls back to the page's first row.
    _showPage: function(wrap) {
        var st = wrap._aovPages, size = this._TABLE_PAGE, text = st.text;
        var pages = Math.ceil(st.view.length / size);
        st.page = Math.max(0, Math.min(st.page, pages - 1));
        var from = st.page * size, to = Math.min(from + size, st.view.length);
        var table = wrap.querySelector('table');
        table.replaceChild(this._tableBody(st.view.slice(from, to), st.cols, st.keys, st.look), table.tBodies[0]);
        this._linkShown(table);
        var frame = table.closest('.aov-table-frame');
        if (frame) frame.scrollTop = 0;
        var shown = [];
        for (var p = 0; p < pages; p++) {
            if (p === 0 || p === pages - 1 || Math.abs(p - st.page) <= 2) shown.push(p);
        }
        wrap.querySelectorAll('.aov-table-pager').forEach(function(nav) {
            nav.textContent = '';
            var range = document.createElement('span');
            range.className = 'aov-table-pager-range';
            if (nav.dataset.aovLive) range.setAttribute('aria-live', 'polite');
            range.textContent = text('table_rows', {from: st.number(from + 1), to: st.number(to), total: st.number(st.view.length)});
            nav.appendChild(range);
            var button = function(key, label, disabled) {
                var b = document.createElement('button');
                b.type = 'button';
                b.dataset.aovPage = key;
                b.disabled = disabled;
                label(b);
                nav.appendChild(b);
                return b;
            };
            var arrow = function(b, glyph, before) {
                var s = document.createElement('span');
                s.setAttribute('aria-hidden', 'true');
                s.textContent = glyph;
                if (before) b.insertBefore(s, b.firstChild); else b.appendChild(s);
            };
            button('prev', function(b) { b.textContent = text('previous_page'); arrow(b, '‹ ', true); }, st.page === 0);
            shown.forEach(function(p, k) {
                if (k > 0 && p > shown[k - 1] + 1) {
                    var gap = document.createElement('span');
                    gap.setAttribute('aria-hidden', 'true');
                    gap.textContent = '…';
                    nav.appendChild(gap);
                }
                var b = button(String(p), function(b) {
                    b.textContent = st.number(p + 1);
                    b.setAttribute('aria-label', text('table_page', {page: st.number(p + 1)}));
                }, false);
                if (p === st.page) b.setAttribute('aria-current', 'page');
            });
            button('next', function(b) { b.textContent = text('next_page'); arrow(b, ' ›', false); }, st.page === pages - 1);
        });
    },
    // A pager button: its page, or the one before or after. The focus stays on
    // the same button of the same pager, or on the current page's when that
    // button is now disabled.
    _turnPage: function(wrap, b) {
        var st = wrap._aovPages, key = b.dataset.aovPage;
        var navs = Array.prototype.slice.call(wrap.querySelectorAll('.aov-table-pager'));
        var which = navs.indexOf(b.closest('.aov-table-pager'));
        var focused = document.activeElement === b;
        st.page = key === 'prev' ? st.page - 1 : key === 'next' ? st.page + 1 : Number(key);
        this._showPage(wrap);
        if (!focused) return;
        var nav = wrap.querySelectorAll('.aov-table-pager')[which];
        var again = nav.querySelector('button[data-aov-page="' + key + '"]');
        if (!again || again.disabled) again = nav.querySelector('button[aria-current="page"]');
        again.focus();
    },
    // Sorts every row by column `col` and shows the first page. The order is
    // HTMXObjects' `sortTable`'s on the exact value a cell carries, or else its
    // text: two that read as numbers by their number (an equal number by the
    // texts, numbers in them read whole, a number cell before a text one), else
    // the texts in the reader's language; a second click reverses it. LOCKSTEP:
    // `sortTable` in HTMXObjects, which sorts a table of up to `_TABLE_PAGE` rows.
    _sortPages: function(wrap, col, th) {
        var st = wrap._aovPages, c = st.cols[col];
        var asc = th.dataset.sortDir !== 'asc';
        th.dataset.sortDir = asc ? 'asc' : 'desc';
        th.setAttribute('aria-sort', asc ? 'ascending' : 'descending');
        th.closest('thead').querySelectorAll('th').forEach(function(h) {
            if (h !== th) { delete h.dataset.sortDir; h.removeAttribute('aria-sort'); }
        });
        var words = new Intl.Collator().compare;
        var natural = new Intl.Collator(undefined, {numeric: true}).compare;
        var keyed = st.rows.map(function(r) {
            var v = st.look ? st.look.value(r, c) : r[c], s = ((v === null || v === undefined) ? '' : String(v)).trim();
            return {row: r, text: s, number: parseFloat(s), numeric: !!st.look && typeof v === 'number'};
        });
        keyed.sort(function(a, b) {
            var d;
            if (!isNaN(a.number) && !isNaN(b.number)) {
                d = a.number < b.number ? -1 : a.number > b.number ? 1 : 0;
                if (!d) d = Number(b.numeric) - Number(a.numeric) || (a.numeric ? 0 : natural(a.text, b.text));
            } else d = words(a.text, b.text);
            return asc ? d : -d;
        });
        st.view = keyed.map(function(k) { return k.row; });
        st.page = 0;
        this._showPage(wrap);
    },

    // Public: toggle between Pretty and Raw views inside a captioned plot's
    // <details>. Sets details[data-mode] (CSS keys off it to show/hide
    // [data-view] wrappers) and aria-pressed on the toggle buttons.
    // Lazily renders the chosen view on first switch.
    toggleDataView: function(btn, view) {
        var details = btn.closest('details');
        if (!details) return;
        details.dataset.mode = view;
        var group = details.querySelector('[role="group"]');
        if (group) {
            group.querySelectorAll('button[data-view]').forEach(function(b) {
                if (b.dataset.view === view) b.setAttribute('aria-pressed', 'true');
                else b.removeAttribute('aria-pressed');
            });
        }
        this._lazyRenderDataView(details, view);
    },

    _lazyRenderDataView: function(details, view) {
        if (view === 'raw') {
            var body = details.querySelector('.aov-data-raw-body');
            if (body && body.dataset.aovRendered !== '1') {
                var pid = body.dataset.aovPlotId;
                var labels = body.dataset.aovLabels ? JSON.parse(body.dataset.aovLabels) : {};
                var columns = body.dataset.aovColumns ? JSON.parse(body.dataset.aovColumns) : null;
                if (pid) this.showPlotData(pid, body, labels, columns);
            }
        } else if (view === 'pretty') {
            var body = details.querySelector('.aov-data-pretty-body');
            if (body && body.dataset.aovRendered !== '1') {
                var pid = body.dataset.aovPlotId;
                var opts = body.dataset.aovSummaryOpts ? JSON.parse(body.dataset.aovSummaryOpts) : {};
                if (pid) this.renderPrettySummary(pid, body, opts);
            }
        }
        // Also a table the caller wrote (`summary_table=`).
        this._frameTables(details);
    },

    // Public: render a "point (lo–hi)" pretty summary table from the live
    // Vega view's source_0, which already holds the aggregated columns
    // produced by Julia. Two modes:
    //   1. Auto-detect: looks for __point__ or __median__ as the central col,
    //      and lo_<prob>_ / hi_<prob>_ pairs for the intervals (used by
    //      pointinterval/gradient/dot/lineribbon).
    //   2. Explicit (opts.bands): caller passes [[loCol, hiCol, width, prob?], ...]
    //      and opts.point_col (the bands= forms). `width` is the stated central
    //      mass (`95%`, `prob` its number) or the bound columns (`q025–q975`).
    //
    //   opts.ci: 'outer' (default, widest band) | 'inner' | Number (closest prob)
    //   opts.sigfigs: significant figures for estimates and bounds. Without it
    //      the interval's width sets the digits, as in the tooltip.
    //      Numeric row keys stay distinct independently of this setting.
    //   opts.value_label: the name of the value column (default 'value'), its
    //      heading when the figure gives it no label
    //   opts.table_columns: the columns to show (`_columnChoice`)
    //   opts.point: 'mean' when the point is the mean (default: the median)
    //   opts.point_label: a caption word replacing the median/mean text
    renderPrettySummary: function(id, container, opts) {
        opts = opts || {};
        if (container.dataset.aovRendered === '1') return;
        var text = this._texts(container);
        var groups = this._summaryGroups(id, opts);
        if (!groups || !groups.some(function(g) { return g.rows.length; })) {
            container.textContent = text('no_summary');
            container.dataset.aovRendered = '1';
            return;
        }
        container.innerHTML = '';
        var labels = opts.labels || {};
        var self = this, fig = this._tableFigure(id);
        groups.forEach(function(g) {
            self._addTableHeading(container, groups, g, labels);
            var built = self._buildPrettyRows(g.rows, opts, text, fig, self._columnChoice(opts.table_columns, g));
            if (!built) {
                container.appendChild(self._rawTable(id, g, fig, opts.table_columns, container, text));
                return;
            }
            if (built.caption) {
                var cap = document.createElement('figcaption');
                cap.textContent = built.caption;
                cap.style.cssText = 'font-size:0.85em;opacity:0.75;margin:0 0 0.25rem';
                container.appendChild(cap);
            }
            var sources = g.sources && built.order.map(function(i) { return g.sources[i]; });
            container.appendChild(self._buildSortableTable(built.rows, built.cols, container,
                self._tableLink(id, built.rows, sources), built.look));
        });
        this._warnColumns(id, opts.table_columns, this._plotGroups(id) || groups, fig);
        this._frameTables(container);
        container.dataset.aovRendered = '1';
    },

    // The sources of a plot's first dataset that holds a summary. Another layer's
    // rows come first when that layer does (observations under a ribbon), each
    // in a dataset of its own. A source of merged rows that "Show data" leaves
    // out, such as a reference line's, is left out here too. Without a summary,
    // the plot's data as usual.
    _summaryGroups: function(id, opts) {
        var view = this.views[id];
        if (!view) return null;
        var self = this;
        var hasSummary = function(g) { return self._summaryPlan(g.rows, opts) !== null; };
        var drawn = (this._drawnDatasets(id) || []).map(function(d) { return d.name; });
        var listed = this._plotGroups(id).map(function(g) { return g.label; });
        for (var i = 0; ; i++) {
            var rows;
            try { rows = this._selectFiltered(id, this._withoutPads(view.data('source_' + i))); } catch (e) { break; }
            var groups = this._splitBySource(rows);
            if (!groups.some(hasSummary)) continue;
            groups = groups.filter(function(g) { return g.label === null || listed.indexOf(g.label) !== -1 || hasSummary(g); });
            var place = drawn.indexOf('source_' + i) + 1;
            groups.forEach(function(g) { g.names = g.label !== null ? [g.label] : place ? ['_s' + place] : []; });
            return groups;
        }
        return this._plotGroups(id);
    },

    // The column of the estimate, the bands and the band `opts.ci` picks of
    // rows that hold a summary, or null. LOCKSTEP: `_summary_plan`
    // (src/plot_summary_table.jl).
    _summaryPlan: function(rows, opts) {
        if (!rows || !rows.length) return null;
        var first = rows[0];
        var pointCol = opts.point_col ||
            ('__point__' in first ? '__point__' :
             ('__median__' in first ? '__median__' : null));
        if (!pointCol || !(pointCol in first)) return null;

        var bands; // [{lo, hi, label}, ...] sorted inner→outer
        if (opts.bands && opts.bands.length) {
            // AoV passes explicit bands outermost-first (lineribbon convention);
            // internal representation is inner→outer to match the auto-detect path.
            bands = opts.bands.slice().reverse().map(function(b) {
                var band = {lo: b[0], hi: b[1], label: b[2] || (b[0] + '–' + b[1])};
                if (typeof b[3] === 'number') band.prob = b[3];
                return band;
            });
        } else {
            var probMap = {};
            Object.keys(first).forEach(function(c) {
                var m = /^lo_(\d+(?:_\d+)?)_$/.exec(c);
                if (m && ('hi_' + m[1] + '_') in first) {
                    probMap[m[1]] = parseFloat(m[1].replace('_', '.'));
                }
            });
            var probKeys = Object.keys(probMap);
            if (!probKeys.length) return null;
            probKeys.sort(function(a, b) { return probMap[a] - probMap[b]; });
            bands = probKeys.map(function(k) {
                return {
                    lo: 'lo_' + k + '_',
                    hi: 'hi_' + k + '_',
                    label: Math.round(probMap[k] * 100) + '%',
                    prob: probMap[k]
                };
            });
        }

        var pick;
        var ci = opts.ci;
        if (typeof ci === 'number' && bands[0].prob !== undefined) {
            pick = bands[0]; var bestDiff = Math.abs(pick.prob - ci);
            bands.forEach(function(b) {
                var d = Math.abs(b.prob - ci);
                if (d < bestDiff) { pick = b; bestDiff = d; }
            });
        } else if (ci === 'inner') {
            pick = bands[0];
        } else {
            pick = bands[bands.length - 1];
        }
        return {pointCol: pointCol, bands: bands, pick: pick};
    },

    // A cell of the summary's value column, `s` = {median, lo, hi}: as the
    // tooltip and the readout write it (`_readoutText`), or with `sigfigs` each
    // number at that many significant digits, in the same form. An estimate
    // without both bounds stands alone, and `–` stands for none. Values that
    // are no numbers are shown as they are.
    // LOCKSTEP: `_summary_cell` (src/plot_summary_table.jl).
    _summaryCell: function(fig, s, sigfigs) {
        var none = function(v) { return v === null || v === undefined || v !== v; };
        if (none(s.median)) return '–';
        var banded = !none(s.lo) && !none(s.hi);
        if ([s.median, s.lo, s.hi].some(function(v) { return !none(v) && typeof v !== 'number'; })) {
            return String(s.median) + (banded ? ' (' + s.lo + '–' + s.hi + ')' : '');
        }
        if (!sigfigs) return this._readoutText(fig.view, {median: s.median, lo: banded ? s.lo : null,
            hi: banded ? s.hi : null, banded: true, counts: s.counts}, fig.words);
        var self = this, p = Math.min(15, sigfigs);
        var rounded = function(v) { return parseFloat(v.toPrecision(sigfigs)); };
        var unit = this._compactUnit((banded ? [s.median, s.lo, s.hi] : [s.median]).map(rounded), 0, fig.words);
        var write = function(v) {
            var x = rounded(v) / Math.pow(10, unit ? unit.power : 0), a = Math.abs(x);
            return (a > 0 && a < 1e-4 && self._powerText(fig.fmt, x, p)) || fig.fmt(',.' + p + '~r')(x);
        };
        var worded = function(v) { return unit ? unit.before + write(v) + unit.after : write(v); };
        return worded(s.median) + (banded ? ' (' + write(s.lo) + (s.lo < 0 || s.hi < 0 ? ' – ' : '–') + worded(s.hi) + ')' : '');
    },

    // The key columns a summary shows: those the figure draws, and an undrawn
    // one where rows would otherwise read as the same. Tried from the last
    // column on, so numbers go before names.
    // LOCKSTEP: `_summary_keys` (src/plot_summary_table.jl).
    _summaryKeys: function(rows, keys, drawn) {
        var count = function(cols) {
            var seen = new Set();
            rows.forEach(function(r) { seen.add(JSON.stringify(cols.map(function(c) { return r[c] === undefined ? null : r[c]; }))); });
            return seen.size;
        };
        var shown = keys.filter(function(c) { return drawn[c]; });
        if (shown.length === keys.length) return keys;
        var all = count(keys);
        if (count(shown) === all) return shown;
        return keys.slice().reverse().reduce(function(kept, c) {
            var less = kept.filter(function(k) { return k !== c; });
            return drawn[c] || count(less) !== all ? kept : less;
        }, keys);
    },

    // The summary of one dataset's rows, null when they hold none: its rows, the
    // columns to show, how they read (_tableLook) and the caption. `fig` is
    // `_tableFigure`'s, `choice` the columns a page lists.
    // LOCKSTEP: `plot_summary_table` (src/plot_summary_table.jl) is this
    // computation for a lowered spec; test/plot_summary_table.jl compares them.
    _buildPrettyRows: function(rows, opts, text, fig, choice) {
        var plan = this._summaryPlan(rows, opts);
        if (!plan) return null;
        var self = this, first = rows[0], pointCol = plan.pointCol, pick = plan.pick, facts = fig.facts;
        var label = opts.value_label || text('value');
        var pointLabel = opts.point_label || text(opts.point === 'mean' ? 'mean' : 'median');

        var hidden = {};
        hidden[pointCol] = 1;
        plan.bands.forEach(function(b) { hidden[b.lo] = 1; hidden[b.hi] = 1; });

        var visibleSourceCols = Object.keys(first).filter(function(c) {
            return !hidden[c] && c !== label && c.indexOf('__') !== 0;
        });
        // Categorical first (alpha), then numeric (alpha), then the value col.
        var stringCols = [], numericCols = [];
        visibleSourceCols.forEach(function(c) {
            var isNumeric = false;
            for (var i = 0; i < rows.length; i++) {
                var v = rows[i][c];
                if (v === null || v === undefined || v === '') continue;
                isNumeric = (typeof v === 'number');
                break;
            }
            (isNumeric ? numericCols : stringCols).push(c);
        });
        stringCols.sort(); numericCols.sort();
        var allKeys = stringCols.concat(numericCols);
        var cols = this._chosenColumns(choice, allKeys.concat([label])) ||
            this._summaryKeys(rows, allKeys, facts.drawn).concat([label]).map(function(n) { return {name: n, given: null}; });
        var shown = cols.map(function(c) { return c.name; });
        // Rows read along the columns shown, then along the others, each in the
        // order the figure states for it.
        var keyCols = shown.filter(function(c) { return c !== label; });
        keyCols = keyCols.concat(allKeys.filter(function(c) { return keyCols.indexOf(c) === -1; }));

        // Julia's summaries come in hash order, so read along the key columns.
        // `order[i]` is the place in `rows` of the row built into `built[i]`.
        var empty = function(v) { return v === null || v === undefined; };
        var places = {};
        keyCols.forEach(function(c) { if (facts.orders[c]) places[c] = self._statedPlaces(facts.orders[c], rows, c); });
        var order = rows.map(function(r, i) { return i; }).sort(function(ia, ib) {
            var a = rows[ia], b = rows[ib];
            for (var i = 0; i < keyCols.length; i++) {
                var c = keyCols[i], x = a[c], y = b[c];
                if (empty(x) || empty(y)) {
                    if (empty(x) && empty(y)) continue;
                    return empty(x) ? 1 : -1;
                }
                if (places[c] && places[c][ia] !== places[c][ib]) return places[c][ia] < places[c][ib] ? -1 : 1;
                var d = self._compareKeys(x, y);
                if (d) return d;
            }
            return ia - ib;
        });
        var estimates = new Map();
        var built = order.map(function(i) {
            var r = rows[i], out = {};
            visibleSourceCols.forEach(function(c) { out[c] = r[c]; });
            out[label] = self._summaryCell(fig, {median: r[pointCol], lo: r[pick.lo], hi: r[pick.hi],
                counts: opts.counts}, opts.sigfigs);
            estimates.set(out, r[pointCol]);
            return out;
        });
        var exact = {};
        keyCols.forEach(function(c) {
            var types = facts.types[c] || {};
            if (numericCols.indexOf(c) !== -1 && !types.temporal) exact[c] =
                self._distinctNumbers(fig.fmt, rows.map(function(r) { return r[c]; }), self._isCode(types));
        });
        var heads = this._distinctHeadings(cols.map(function(c) {
            var source = c.name === label ? pointCol : c.name;
            return {name: c.name, given: c.given, title: facts.titles[source] || (c.name === label ? facts.value : null),
                tip: facts.tips[source], axis: facts.axes[source]};
        }));
        var look = this._tableLook(fig, heads, {exact: exact, estimate: label, of: function(r) { return estimates.get(r); }});
        var caption = shown.indexOf(label) === -1 ? null : text('interval', {point: pointLabel, width: pick.label});
        return {rows: built, cols: shown, look: look, caption: caption, order: order};
    },

    // Wire a signal to an HTMX GET request (`to_node(...; signals=…)`).
    // A page that loads no HTMX has no server to ask: a card saved with
    // "⬇ HTML" or a `to_html` page. There the signal still drives the plot
    // (a brush still highlights), the request is never sent, and a line
    // under the plot says that a selection no longer updates the page
    // (`_serverNote`). Never a ReferenceError from the debounced callback.
    signalToHtmx: function(id, signal, url, target, swap, debounceMs) {
        var self = this;
        debounceMs = debounceMs || 300;
        var timer = null;
        this.onSignal(id, signal, function(name, value) {
            clearTimeout(timer);
            timer = setTimeout(function() {
                if (typeof htmx === 'undefined' || !htmx.ajax) return;
                var params = typeof value === 'object' ? value : {};
                var qs = Object.keys(params).map(function(k) {
                    return encodeURIComponent(k) + '=' + encodeURIComponent(JSON.stringify(params[k]));
                }).join('&');
                var fullUrl = qs ? url + '?' + qs : url;
                htmx.ajax('GET', fullUrl, {target: target, swap: swap || 'innerHTML'});
            }, debounceMs);
        });
        // The wiring runs after the embed, which waits for every script of
        // the page (`htmxoReady`), so a page that loads HTMX has it by now.
        // A page still parsing runs its deferred scripts first.
        var check = function() { if (typeof htmx === 'undefined' || !htmx.ajax) self._serverNote(id); };
        if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', check, {once: true});
        else check();
    },
    // The line under a `signals=`-wired plot on a page with no server, in
    // the card's language (the `no_server` text). One per plot: a card saved
    // from a page that showed it keeps that line.
    _serverNote: function(id) {
        var el = this._els[id];
        if (!el || !el.parentNode) return;
        var host = el.parentNode;
        if (host.querySelector(':scope > .aov-server-note[data-aov-note-for="' + id + '"]')) return;
        var note = document.createElement('p');
        note.className = 'aov-server-note';
        note.setAttribute('data-aov-note-for', id);
        note.style.cssText = 'margin:.25em 0 0;font-size:.85em;opacity:.75';
        note.textContent = this._texts(el)('no_server');
        host.insertBefore(note, el.nextSibling);
    },

    // Client-side encoding remapping: swap color/row/column fields without server round-trip
    // Re-facet a plot client-side (the channel picker). The mapping is kept
    // (minus its data copy) so update_spec can re-apply it to a refreshed
    // spec when no picker builder is registered for the plot.
    remapEncoding: function(id, mapping) {
        var self = this;
        this._settleWaiting(id);
        var spec = this._remappedSpec(id, mapping);
        if (!spec) return;
        // Ribbon groups that rows sent since the first render brought.
        var live = (this._liveRows[id] || {})[this._topDataset(this._origSpecs[id] || spec)];
        if (live) spec = this._withRibbonGroups(spec, live) || spec;
        var kept = Object.assign({}, mapping);
        delete kept._comboData;
        this._mappings[id] = kept;
        // Re-embed, but preserve the TRUE original spec
        var savedOrig = this._origSpecs[id];
        this._embed(id, spec, this._embedOpts[id], true);
        this._origSpecs[id] = savedOrig;
        // Other channels: other headings and columns in the data tables.
        this.whenReady(id, function() { self._refreshTables(id); });
    },

    // The colour encoding a remap assigns to `field`. A field the layer
    // was authored with keeps its authored scale (palette, category
    // order), sort, legend and conditions (`lowclip`/`highclip`); any
    // other field gets the default scheme.
    _remappedColor: function(authored, field, title) {
        var enc = {field: field, type: 'nominal', title: title};
        if (authored && authored.field === field) {
            ['scale', 'sort', 'legend', 'condition'].forEach(function(k) {
                if (authored[k] !== undefined) enc[k] = authored[k];
            });
        }
        return enc;
    },

    // `color` with the legend look AoV gave its layer (`swatch`, the layer's
    // `_aovSwatch`: src/to_vegalite.jl `_apply_legend_swatches!`), so a
    // coloured ribbon's swatch stays drawn like its median line whatever
    // field the picker colours it by. Keys the colour's own legend sets win;
    // `legend: null` stays.
    _swatchColor: function(swatch, color) {
        if (!swatch || !color || color.legend === null) return color;
        var own = color.legend || {}, legend = Object.assign({}, swatch, own);
        // The swatch's row height suits its own symbol and would cut a taller one.
        if ((own.symbolType || own.symbolSize) && !own.clipHeight) delete legend.clipHeight;
        return Object.assign({}, color, {legend: legend});
    },

    // Explicit domains and category orders belong to the authored field.
    // Each remap starts from the original spec, so choosing that field again
    // restores them. Keep other scale settings and non-array sort policies.
    _clearRemappedAxisDomain: function(enc, field) {
        if (enc.field === field) return;
        if (enc.scale && typeof enc.scale === 'object') {
            delete enc.scale.domain;
            if (Object.keys(enc.scale).length === 0) delete enc.scale;
        }
        if (Array.isArray(enc.sort)) delete enc.sort;
        // Tick values belong to the field too (a log axis's 1-2-5 values,
        // `_apply_log_ticks!`, are read from its rows), and with them the
        // count the lowering states for a listed set (`_apply_listed_ticks!`).
        if (enc.axis && typeof enc.axis === 'object') {
            if (enc.axis.labelExpr === enc._aovCategoryLabelExpr) delete enc.axis.labelExpr;
            var count = this._listedCount(enc.axis.values);
            if (count !== undefined && JSON.stringify(enc.axis.tickCount) === JSON.stringify(count)) delete enc.axis.tickCount;
            delete enc.axis.values;
        }
        delete enc._aovCategoryLabelExpr;
    },

    // The count of a listed set of tick values: its length, or for a list a
    // signal computes, that length as a signal (`null`, no count, while the
    // signal holds no list). The same as `_listed_tick_count`
    // (src/to_vegalite.jl).
    _listedCount: function(values) {
        if (Array.isArray(values)) return values.length ? values.length : undefined;
        if (values && typeof values === 'object' && typeof values.signal === 'string') {
            return {signal: 'isArray(' + values.signal + ') ? length(' + values.signal + ') : null'};
        }
        return undefined;
    },

    // An axis that lists its tick `values` draws each of them. Vega halves
    // a listed set until it fits the axis's tick count (twelve monthly
    // values under a count of 7 leave six), and a count reaches an axis from
    // `config`: the cap below or an authored `config.axisX`. So a listing
    // axis states the count of its own values, which Vega takes before any
    // `config` count; a `tickCount` written beside the values stays. The
    // lowering states it for its own specs (`_apply_listed_ticks!`,
    // src/to_vegalite.jl); this covers a spec that was not lowered there.
    _listedTicks: function(node) {
        if (!node || typeof node !== 'object') return node;
        var self = this, enc = node.encoding;
        if (enc && typeof enc === 'object') ['x', 'y'].forEach(function(ch) {
            var ax = enc[ch] && enc[ch].axis;
            var count = ax && typeof ax === 'object' && ax.tickCount === undefined ? self._listedCount(ax.values) : undefined;
            if (count !== undefined) ax.tickCount = count;
        });
        ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(key) {
            if (Array.isArray(node[key])) node[key].forEach(function(sub) { self._listedTicks(sub); });
        });
        self._listedTicks(node.spec);
        return node;
    },

    // Before the compile: each listing axis states its tick count
    // (`_listedTicks`), and the tick count the lowering wrote for an
    // authored size (`_apply_tick_cap!`, src/to_vegalite.jl; recorded in
    // `_aov.tickCap`) is dropped, so the compiled axes carry Vega-Lite's own
    // count, which the tick rule replaces (`_tickRulePatch`; an axis the rule
    // leaves alone gets back the 7 or 5 it had). That count is a fallback
    // for a renderer without the rule; an authored count (`config.axis*`,
    // an encoding's `axis.tickCount`) is kept.
    _capTicks: function(id, s) {
        if (!s || typeof s !== 'object') return s;
        this._listedTicks(s);
        var cap = s._aov && s._aov.tickCap, cfg = s.config;
        if (!cap || typeof cap !== 'object' || !cfg || typeof cfg !== 'object') return s;
        Object.keys(cap).forEach(function(key) {
            var g = cfg[key];
            if (!g || typeof g !== 'object' || g.tickCount !== cap[key]) return;
            g = cfg[key] = Object.assign({}, g);
            delete g.tickCount;
            if (!Object.keys(g).length) delete cfg[key];
        });
        return s;
    },

    // --- Tick spacing ---
    // Ticks on a continuous number axis are at least 90 px apart on x and
    // 42 px apart on y, with the step rounded up to 1, 2 or 5 times a power
    // of ten: the rule of the hand-made explainer pictures (`niceTicks`,
    // BayesianRegressionReports explainers/page/plot.js; snag
    // `i-compared-the-a-8c101254`, decision `1cvwe8d`). Vega rounds the step
    // span / count to the NEAREST such number, so a count of one tick per
    // 42 px can still draw them half as far apart: 0, 0.2, …, 1.2 on a
    // 162 px plot of 0–1.15, where the pictures show 0, 0.5, 1. So each such
    // axis computes its count in the view, from its drawn length and its
    // scale's domain, as the count of the rounded-up step, which Vega's tick
    // generator then lands on exactly: at most floor(length / 90) ticks on x
    // (at least 3) and round(length / 42) on y (at least 2), and where fewer
    // than two multiples of that step lie in the domain, the next finer step
    // (5, 2, 1, 0.5, …; two steps down always fit two), as one tick gives no
    // scale to read a magnitude from. A resize, a zoom or new rows change
    // the count with the length or the domain. A domain of no width keeps
    // Vega-Lite's count.
    // The rule replaces Vega-Lite's own count (`ceil(<size>/40)`) on an
    // axis that lists no values, of a linear, pow or sqrt scale that bins
    // nothing; a count the figure sets is compiled as a number and stays,
    // and log, time, binned and category axes keep the ticks they had: a
    // time, utc, log or symlog axis that takes Vega-Lite's count (or none)
    // asks for 7 across and 5 up, or one per 40 px where fewer fit, as every
    // axis did before (the lowering's `_TICK_CAP`, and this runtime's for a
    // container-sized plot).
    // LOCKSTEP: the Julia patch for vsave (src/tick_rule.jl).
    /* standalone */ _tickRulePatch: function(vg) {
        var defaultCount = /^ceil\([A-Za-z_$][\w$]*\/40\)$/;
        var types = ['linear', 'pow', 'sqrt'], capped = ['time', 'utc', 'log', 'symlog'];
        var orients = {bottom: true, top: true, left: false, right: false};
        function tickRuleExpr(scale, across, fallback) {
            var S = JSON.stringify(scale), D = 'domain(' + S + ')', R = 'abs(span(' + D + '))';
            var L = 'abs(span(range(' + S + ')))';
            var n = across ? 'max(3, floor(' + L + ' / 90))' : 'max(2, round(' + L + ' / 42))';
            var r = '(' + R + ' / ' + n + ')', p = 'pow(10, floor(log(' + r + ') / LN10))', m = '(' + r + ' / ' + p + ')';
            var j = '((' + m + ' > 1.000000001) + (' + m + ' > 2.000000001) + (' + m + ' > 5.000000001))';
            var lo = 'min(' + D + '[0], peek(' + D + '))', hi = 'max(' + D + '[0], peek(' + D + '))';
            var step = function(t) { return '(' + p + ' * ' + t + '[' + j + '])'; };
            var fits = function(s) { return '(floor(' + hi + ' / ' + s + ' + 1e-9) - ceil(' + lo + ' / ' + s + ' - 1e-9) >= 1)'; };
            var a = step('[1, 2, 5, 10]'), b = step('[0.5, 1, 2, 5]'), c = step('[0.2, 0.5, 1, 2]');
            return 'isFinite(' + r + ') && ' + r + ' > 0 ? ' + R + ' / (' + fits(a) + ' ? ' + a + ' : ' + fits(b) + ' ? ' + b + ' : ' + c + ') : ' + fallback;
        }
        function tickCapExpr(scale, across) {
            return 'min(' + (across ? 7 : 5) + ', ceil(abs(span(range(' + JSON.stringify(scale) + '))) / 40))';
        }
        (function walk(g, scales) {
            scales = Object.assign({}, scales);
            (g.scales || []).forEach(function(s) { if (s && typeof s.name === 'string') scales[s.name] = s; });
            (g.axes || []).forEach(function(a) {
                var t = a.tickCount, s = scales[a.scale], across = orients[a.orient];
                if (!s || across === undefined || a.values !== undefined) return;
                var own = t && typeof t.signal === 'string' && defaultCount.test(t.signal), type = s.type || 'linear';
                if (own && types.indexOf(type) !== -1 && !s.bins) {
                    a.tickCount = {signal: tickRuleExpr(a.scale, across, t.signal)};
                    return;
                }
                if ((own || t === undefined) && capped.indexOf(type) !== -1) a.tickCount = {signal: tickCapExpr(a.scale, across)};
            });
            (g.marks || []).forEach(function(m) { if (m.type === 'group') walk(m, scales); });
        })(vg, {});
        return vg;
    } /* end standalone */,

    // The `calculate` expression of a ribbon interval drawing's dodge on
    // the ribbon's own x axis: `field` moved by the step of the row's
    // `by` group in `domain`, added on a linear axis, multiplied in as
    // `exp` of a log step on a log one. The same formula as
    // `_ribbon_dodge_expr` (src/ribbon_view.jl); a row outside `domain`
    // stays at its x. With `stepSignal`, the step between groups (span / n)
    // is read from that signal (_bindDodge).
    _dodgeXExpr: function(field, by, domain, span, scale, stepSignal) {
        var f = 'datum[' + JSON.stringify(field) + ']';
        var n = domain.length;
        if (!by || n < 2) return 'isValid(' + f + ') ? ' + f + ' : null';
        var k = 'indexof(' + JSON.stringify(domain) + ', datum[' + JSON.stringify(by) + '])';
        var d = '(' + k + ' < 0 ? 0 : (' + k + ' - ' + (n - 1) / 2 + ') * ' + (stepSignal || span / n) + ')';
        return 'isValid(' + f + ') ? ' + (scale === 'log' ? f + ' * exp(' + d + ')' : f + ' + ' + d) + ' : null';
    },

    // The dodge of a ribbon's interval drawing follows its x values too: its
    // step is a share of the smallest gap between them (`_aov.dodgeX.span`),
    // so a new dose ladder brings another step. Each embed reads the step
    // from a signal (a top-level param of the spec it compiles), which a
    // swap of rows sets (_swapData), and the structure key leaves the span
    // and the expression built from it out (_structureKey).
    _DODGE_STEP: 'aov_dodge_step',
    // The step between dodged groups of a dodge recipe; undefined when the
    // recipe dodges nothing (no colour, or one group).
    _dodgeStep: function(dx) {
        return dx && typeof dx === 'object' && dx.by && Array.isArray(dx.domain) && dx.domain.length >= 2 &&
            typeof dx.span === 'number' ? dx.span / dx.domain.length : undefined;
    },
    // The spec an embed compiles (a copy), with its dodge expressions reading
    // the step from the signal.
    _bindDodge: function(s) {
        var self = this, dx = s && s._aov && s._aov.dodgeX, step = self._dodgeStep(dx), found = false;
        if (step === undefined) return s;
        (function walk(node) {
            if (!node || typeof node !== 'object') return;
            (Array.isArray(node.transform) ? node.transform : []).forEach(function(t) {
                if (!t || t.as !== dx.as || typeof t.calculate !== 'string') return;
                t.calculate = self._dodgeXExpr(dx.field, dx.by, dx.domain, dx.span, dx.scale, self._DODGE_STEP);
                found = true;
            });
            ['layer', 'hconcat', 'vconcat', 'concat'].forEach(function(key) {
                if (Array.isArray(node[key])) node[key].forEach(walk);
            });
            walk(node.spec);
        })(s);
        if (found) s.params = (Array.isArray(s.params) ? s.params : []).concat([{name: self._DODGE_STEP, value: step}]);
        return s;
    },

    // Whether a layer was given a fixed colour (`visual(...; color=...)`):
    // a literal mark colour, or AoV's theme-following ink style
    // (`color=:ink`), which a composite mark (errorbar, boxplot) carries
    // on its drawn parts. A colour remap leaves such layers alone, as the
    // server-side picker does (`_visual_static_channels`).
    _fixedMarkColor: function(l) {
        var mark = l && l.mark;
        if (!mark || typeof mark !== 'object') return false;
        var ink = function(m) {
            var style = m && typeof m === 'object' ? m.style : undefined;
            return style === 'aov-ink' || style === 'aov-background' ||
                (Array.isArray(style) && (style.indexOf('aov-ink') !== -1 || style.indexOf('aov-background') !== -1));
        };
        return !!mark.color || ink(mark) ||
            Object.keys(mark).some(function(k) { return ink(mark[k]); });
    },

    // Keep picker combinations in the dataflow: live rows replace the initial
    // input at embed time, and later data operations update it in place. The
    // prebuilt values still let cross-source facet broadcasting discover its
    // groups; a broadcast guide row without the components keeps that value.
    _withComboTransforms: function(spec, mapping) {
        var combos = mapping._comboFields || {};
        var transforms = Object.keys(combos).map(function(name) {
            var fields = combos[name].map(function(f) { return 'datum[' + JSON.stringify(f) + ']'; });
            var present = fields.map(function(f) { return 'isDefined(' + f + ')'; }).join(' && ');
            var value = fields.map(function(f) { return '(' + f + ' == null ? "" : toString(' + f + '))'; }).join(' + " / " + ');
            return {calculate: '(' + present + ') ? ' + value + ' : datum[' + JSON.stringify(name) + ']', as: name};
        });
        if (transforms.length) {
            var host = !spec.data && spec.spec && spec.spec.data ? spec.spec : spec;
            host.transform = transforms.concat(host.transform || []);
        }
        return spec;
    },

    // The counts AoV's own transforms write for the marks they compute: an
    // ECDF's (`ecdf_to_vl`) and a faceted histogram's (`histogram_to_vl`).
    _MARK_COUNTS: ['__cumulative_count__', '__total_count__', '__ecdf_unique__', '__count__'],

    // The spec `remapEncoding` embeds: the stored original with `mapping`
    // applied. Embeds nothing.
    _remappedSpec: function(id, mapping) {
        var self = this;
        mapping = Object.assign({}, mapping);
        ['x', 'y', 'color', 'row', 'column'].forEach(function(ch) {
            if (mapping[ch]) mapping[ch] = self._fieldRef(mapping[ch]);
        });
        if (Array.isArray(mapping._dimensions)) mapping._dimensions = mapping._dimensions.map(self._fieldRef);
        var orig = this._origSpecs[id];
        if (!orig) { console.warn('AoV.remapEncoding: no stored spec for', id); return null; }
        var spec = this._cloneSpec(orig, false);

        // If combo data was pre-built by the caller (multi-select picker),
        // inject it into the cloned spec so combos are available to all channels
        if (mapping._comboData && mapping._comboData.values) {
            if (spec.data && spec.data.values) spec.data = mapping._comboData;
            else if (spec.spec && spec.spec.data) spec.spec.data = mapping._comboData;
        }

        // Picker labels, for legend, axis and facet header titles.
        var _titles = mapping._comboTitles || {};
        function _fieldTitle(f) { var name = self._fieldName(f); return _titles[name] || name; }
        function _inferType(v) {
            if (typeof v === 'number') return 'quantitative';
            if (typeof v === 'string' && /^\d{4}-\d{2}-\d{2}/.test(v)) return 'temporal';
            return 'nominal';
        }
        // The picker's detail channel: fields Vega-Lite groups by without
        // giving them a visual property. `_dimensions` is its full contents.
        function _remapDetail(layers) {
            if (!mapping._dimensions) return;
            var detail = mapping._dimensions.map(function(f) { return {field: f, type: 'nominal'}; });
            layers.forEach(function(l) {
                if (!l || !l.encoding) return;
                if (detail.length) l.encoding.detail = self._cloneSpec(detail.length === 1 ? detail[0] : detail, false);
                else delete l.encoding.detail;
            });
        }
        // A fitted curve, a density, an ECDF and a faceted histogram's bars are
        // computed in the layer's transforms once per mark, so they group by the
        // columns that tell its marks apart, and by the panels' columns, because
        // Vega-Lite may run them before it splits the rows into panels.
        // `_ungroup` takes those out before the channels change, and `_regroup`
        // puts in the new ones. `facet` is the operator around the layer.
        function _markFields(l) {
            var enc = l && l.encoding || {}, fields = [];
            ['color', 'detail', 'strokeDash', 'shape'].forEach(function(ch) {
                [].concat(enc[ch] || []).forEach(function(d) {
                    if (d && d.field !== undefined && d.type !== 'quantitative' && fields.indexOf(d.field) === -1) fields.push(d.field);
                });
            });
            return fields;
        }
        function _panelFields(l, facet) {
            var enc = l && l.encoding || {}, fields = [];
            [facet, facet && facet.row, facet && facet.column, enc.row, enc.column, enc.facet].forEach(function(f) {
                if (f && f.field !== undefined && fields.indexOf(f.field) === -1) fields.push(f.field);
            });
            return fields;
        }
        function _markTransforms(l) {
            var ts = l && (l._aovFit || l).transform;
            return (Array.isArray(ts) ? ts : []).filter(function(t) {
                return t && (t.density || t.regression || t.loess ||
                    [].concat(t.window || [], t.joinaggregate || [], t.aggregate || []).some(function(o) {
                        return o && self._MARK_COUNTS.indexOf(o.as) !== -1;
                    }));
            });
        }
        function _groupFields(l, facet) {
            // One fit over all rows in a fixed colour stays one fit.
            var fixed = !l || l._keep_color || self._fixedMarkColor(l);
            return (fixed ? [] : _markFields(l)).concat(_panelFields(l, facet));
        }
        function _ungroup(l, facet) {
            var fields = _groupFields(l, facet);
            _markTransforms(l).forEach(function(t) {
                t.groupby = (t.groupby || []).filter(function(f) { return fields.indexOf(f) === -1; });
            });
        }
        function _regroup(l, facet) {
            var fields = _groupFields(l, facet);
            _markTransforms(l).forEach(function(t) {
                t.groupby = (t.groupby || []).slice();
                fields.forEach(function(f) { if (t.groupby.indexOf(f) === -1) t.groupby.push(f); });
                if (!t.groupby.length) delete t.groupby;
            });
        }
        // The rows of a fit computed in Julia hold as long as the pick
        // splits it into the same groups and panels over the same axes. Else
        // the browser fits its line (`_browserFits`). `_splits` lists what
        // each fit is split by; `_refit` compares that list to the one from
        // before the pick. A `facet` splits the figure's own table only: rows
        // a layer holds itself, as in a figure drawn without panels, would
        // all be drawn in every panel.
        function _splits(layers) {
            return layers.filter(function(l) { return l && l._aovFit; }).map(function(l) {
                var by = {};
                l._aovFit.transform.forEach(function(t) {
                    (t.groupby || []).forEach(function(f) { by[self._fieldName(f)] = true; });
                });
                return [l, JSON.stringify(Object.keys(by).sort())];
            });
        }
        function _refit(before, layers, facet) {
            var now = _splits(layers);
            return self._browserFits(spec, function(l) {
                var split = function(list) { return (list.find(function(e) { return e[0] === l; }) || [])[1]; };
                var fit = l._aovFit.transform.find(_fitted);
                return split(before) !== split(now) || l.data && _panelFields(l, facet).length || [['x', fit.on], ['y', fit[_fitted(fit)]]].some(function(axis) {
                    return mapping[axis[0]] && self._fieldName(mapping[axis[0]]) !== self._fieldName(axis[1]);
                });
            });
        }
        // The key under which a fit's transform names the column it fits, if `t` is one.
        function _fitted(t) { return t && (t.loess ? 'loess' : t.regression ? 'regression' : ''); }
        // Each axis swap rewrites the encoding's field, re-infers its type from
        // a sample value, and refreshes the axis title and any tooltip entry
        // naming the old field. An empty field keeps the axis. Layers tagged
        // `_no_axis_remap` (value axes bound to computed columns) are skipped,
        // and so is a fit still drawn from Julia's rows, whose axes the
        // pick left alone.
        function _remapAxis(axis, layers) {
            var newField = mapping[axis];
            if (!newField) return;
            var host = spec.data && Array.isArray(spec.data.values) ? spec : spec.spec;
            var vals = host && host.data && Array.isArray(host.data.values) ? host.data.values : [];
            var name = self._fieldName(newField);
            var row = vals.find(function(r) { return r && r[name] !== undefined && r[name] !== null; });
            var newType = row ? _inferType(row[name]) : null;
            layers.forEach(function(l) {
                if (!l || l._no_axis_remap || l._aovFit) return;
                var enc = l.encoding && l.encoding[axis];
                if (!enc || typeof enc !== 'object' || enc.field === undefined) return;
                // The axis is what a fit is computed over. It draws the fit's
                // own columns, which are named after the axes unless `as` says
                // otherwise.
                var fit = (l.transform || []).find(_fitted);
                if (fit) fit[axis === 'x' ? 'on' : _fitted(fit)] = newField;
                if (fit && fit.as) {
                    self._clearRemappedAxisDomain(enc, newField);
                    enc.title = _fieldTitle(newField);
                    return;
                }
                var oldField = enc.field;
                if (newType) {
                    enc.type = newType;
                    // A log/sqrt/pow scale makes no sense on a category axis, and
                    // Vega-Lite would ignore it with a warning.
                    if (newType !== 'quantitative' && enc.scale &&
                        ['log', 'sqrt', 'pow'].indexOf(enc.scale.type) !== -1) delete enc.scale.type;
                }
                self._clearRemappedAxisDomain(enc, newField);
                enc.field = newField;
                enc.title = _fieldTitle(newField);
                [].concat(l.encoding.tooltip || []).forEach(function(t) {
                    if (!t || t.field !== oldField) return;
                    t.field = newField;
                    t.title = _fieldTitle(newField);
                    if (newType) t.type = newType;
                });
            });
        }

        // Per-panel-Y concat (`scales(Y=(; scale=Dict(...)))`): an `hconcat`
        // of per-column facet views, or the panels of a row facet's stack
        // (`vconcat`) or a wrap's `concat`, whose children record
        // `_aovPanel` (`_per_row_y_vconcat!`, `_per_wrap_y_concat!`). Remap
        // color/detail/axes in EVERY child (and rows of the hconcat),
        // preserving each child's Y scale type and filter. The channel the
        // scale keys are bound to (the column, or the panels' row or wrap)
        // is not remappable, so it logs and no-ops (the picker should pin
        // it); nor is a column on panels, which are not facets.
        var panelsC = (spec.hconcat && Array.isArray(spec.hconcat)) ? null : this._panelKids(spec);
        var stackC = !!panelsC;
        var kidsC = (spec.hconcat && Array.isArray(spec.hconcat)) ? spec.hconcat : panelsC;
        if (kidsC) {
            // A child's layers: a facet view's inner ones, a stack panel's own.
            function _kidLayersC(child) {
                var layersC = child && (stackC ? child.layer : child.spec && child.spec.layer);
                return Array.isArray(layersC) ? layersC : null;
            }
            var layersC = [].concat.apply([], kidsC.map(function(child) { return _kidLayersC(child) || []; }));
            var splitC = _splits(layersC);
            kidsC.forEach(function(child) { (_kidLayersC(child) || []).forEach(function(l) { _ungroup(l, child.facet); }); });
            if ('column' in mapping) {
                console.info(stackC ?
                    'AoV.remapEncoding: column remap is not supported on per-panel-scale (stacked or wrapped) figures; keeping the authored panels.' :
                    'AoV.remapEncoding: column remap is not supported on per-column-scale (hconcat) figures; keeping the authored column field.');
            }
            if (stackC && 'row' in mapping) {
                console.info('AoV.remapEncoding: row remap is not supported on per-panel-scale (stacked or wrapped) figures; keeping the authored panels.');
            }
            if ('color' in mapping) {
                var cfC = mapping.color;
                kidsC.forEach(function(child) {
                    var layersC = _kidLayersC(child);
                    if (!layersC) return;
                    layersC.forEach(function(l) {
                        if (!l || !l.encoding || l._keep_color || self._fixedMarkColor(l)) return;
                        if (cfC) {
                            l.encoding.color = self._swatchColor(l._aovSwatch,
                                self._remappedColor(l.encoding.color, cfC, _fieldTitle(cfC)));
                        } else {
                            delete l.encoding.color;
                        }
                    });
                });
            }
            if (!stackC && 'row' in mapping) {
                var rfC = mapping.row;
                spec.hconcat.forEach(function(child) {
                    if (!child || !child.facet) return;
                    if (rfC) {
                        child.facet.row = {field: rfC, type: 'nominal', title: _fieldTitle(rfC)};
                    } else {
                        delete child.facet.row;
                    }
                });
            }
            _remapDetail(layersC);
            kidsC.forEach(function(child) { (_kidLayersC(child) || []).forEach(function(l) { _regroup(l, child.facet); }); });
            if (_refit(splitC, layersC)) {
                layersC = [].concat.apply([], kidsC.map(function(child) { return _kidLayersC(child) || []; }));
            }
            _remapAxis('x', layersC);
            _remapAxis('y', layersC);

            // Re-broadcast cross-source layers after row mutations (a stack's
            // panel filters keep rows without the row field themselves).
            if (!stackC) this._broadcastCrossSource(spec);

            return this._fitPanelLabels(this._withComboTransforms(spec, mapping));
        }

        // Find layers in either simple or faceted structure
        var isFaceted = !!(spec.facet || (spec.spec && spec.spec.layer));
        var view = isFaceted ? spec.spec || {} : spec;
        var layers = view.layer || [view];
        var split = _splits(layers);
        layers.forEach(function(l) { _ungroup(l, spec.facet); });

        // Migrate encoding-based row/column to facet key structure
        // (encoding.row/column is VL inline faceting that conflicts with facet key)
        function _migrateEncodingFacets() {
            var enc = spec.encoding || (spec.spec && spec.spec.encoding);
            if (!enc) {
                // Check sublayer encodings
                layers.forEach(function(l) {
                    if (!l.encoding) return;
                    ['row', 'column'].forEach(function(ch) {
                        if (l.encoding[ch]) {
                            if (!isFaceted) { wrapFaceted(); }
                            spec.facet = spec.facet || {};
                            spec.facet[ch] = spec.facet[ch] || l.encoding[ch];
                            delete l.encoding[ch];
                        }
                    });
                });
                return;
            }
            ['row', 'column'].forEach(function(ch) {
                if (enc[ch]) {
                    if (!isFaceted) { wrapFaceted(); }
                    spec.facet = spec.facet || {};
                    spec.facet[ch] = spec.facet[ch] || enc[ch];
                    delete enc[ch];
                }
            });
        }
        _migrateEncodingFacets();

        // Color remapping
        if ('color' in mapping) {
            var cf = mapping.color;
            var lrMeta = orig._aov && orig._aov.lineribbon;
            if (lrMeta && lrMeta.templateLayers) {
                // Lineribbon per-group layering: rebuild layers from template
                var tmpl = lrMeta.templateLayers;
                var newLayers = [];
                // When the spec uses merged data (with __src filters added by
                // layers_to_vl), the rebuilt LR layers must inherit the same
                // __src filter so they don't render rows from other sources.
                var srcFilter = null;
                for (var li = 0; li < layers.length; li++) {
                    var lll = layers[li];
                    if (lll && lll._lr_layer && Array.isArray(lll.transform)) {
                        for (var ti = 0; ti < lll.transform.length; ti++) {
                            var tf = lll.transform[ti];
                            if (tf && typeof tf.filter === 'string' && tf.filter.indexOf('__src') !== -1) {
                                srcFilter = tf;
                                break;
                            }
                        }
                        if (srcFilter) break;
                    }
                }
                if (cf) {
                    // The legend look the group layers carry (`_aovSwatch`),
                    // which the template layers, lowered before any colour,
                    // lack.
                    var swatch = null;
                    layers.forEach(function(l) {
                        if (!swatch && l && l._lr_layer && l._aovSwatch) swatch = l._aovSwatch;
                    });
                    // One group's layers per value of the new color field in the data
                    var proto = tmpl.map(function(tl) {
                        var gl = JSON.parse(JSON.stringify(tl));
                        gl.transform = srcFilter ? [srcFilter] : [];
                        gl.encoding.color = self._swatchColor(swatch,
                            {field: cf, type: 'nominal', title: _fieldTitle(cf)});
                        if (swatch) gl._aovSwatch = swatch;
                        return gl;
                    });
                    var groups = self._rowGroups(spec.data && spec.data.values || [], cf);
                    // No group yet: the template layers stand in (as the server emits them).
                    newLayers = groups.length ? self._ribbonGroupLayers(proto, cf, groups) :
                        proto.map(function(gl) { gl._lr_layer = true; gl._lr_proto = true; return gl; });
                } else {
                    // No color: use template layers as-is (with __src filter if any)
                    tmpl.forEach(function(tl) {
                        var gl = JSON.parse(JSON.stringify(tl));
                        if (srcFilter) gl.transform = [srcFilter];
                        gl._lr_layer = true;
                        newLayers.push(gl);
                    });
                }
                // Preserve non-lineribbon layers (e.g. cross-source dose VLines)
                // and replace only the tagged lineribbon layers.
                var preserved = layers.filter(function(l) { return !(l && l._lr_layer); });
                var allLayers = preserved.concat(newLayers);
                if (isFaceted) {
                    spec.spec.layer = allLayers;
                } else {
                    spec.layer = allLayers;
                }
                layers = allLayers;
            } else {
                // Non-lineribbon: standard color remapping. Skip layers
                // given a fixed colour (a literal or `:ink`, `_fixedMarkColor`)
                // — e.g. black observation scatters or a theme-ink ribbon —
                // which should not be data-driven by the picker.
                // An interval dodged by its colour (the auto-dodge, and a
                // ribbon's interval drawing) keeps dodging by the colour:
                // left on the old field, a field moved to a facet would
                // draw every panel's interval off centre.
                var dodged = null;
                layers.forEach(function(l) {
                    var c = l && l.encoding && l.encoding.color;
                    if (dodged === null && c && typeof c.field === 'string' && !l._keep_color &&
                            !self._fixedMarkColor(l)) dodged = c.field;
                });
                // A ribbon without a colour mapping has its interval drawing
                // on slots tagged `_undodged` (src/ribbon_view.jl): a new
                // colour dodges it.
                if (dodged === null && cf) layers.forEach(function(l) {
                    if (l && l.encoding && l._undodged && !l.encoding.xOffset)
                        l.encoding.xOffset = {field: cf, type: 'nominal'};
                });
                layers.forEach(function(l) {
                    if (!l || !l.encoding || dodged === null || dodged === cf) return;
                    ['xOffset', 'yOffset'].forEach(function(ch) {
                        var off = l.encoding[ch];
                        if (!off || off.field !== dodged) return;
                        if (cf) l.encoding[ch] = {field: cf, type: 'nominal'}; else delete l.encoding[ch];
                    });
                });
                // A ribbon's interval drawing on the ribbon's own x axis
                // dodges with a `calculate` (`_aov.dodgeX`,
                // src/ribbon_view.jl): rebuilt for the new colour's groups,
                // or undone without a colour. A ribbon without a colour
                // mapping has an undodged recipe (`by` null), which a new
                // colour dodges.
                var dx = spec._aov && spec._aov.dodgeX;
                if (dx && self._fieldName(dodged) === (dx.by || null) && dodged !== (cf || null)) {
                    var dxRows = (spec.data && spec.data.values) || [];
                    var dxDomain = null;
                    layers.forEach(function(l) {
                        var ts = l && Array.isArray(l.transform) ? l.transform : [];
                        ts.forEach(function(t) {
                            if (!t || t.as !== dx.as) return;
                            if (dxDomain === null) {
                                var tag = null;
                                ts.forEach(function(u) {
                                    var m = u && typeof u.filter === 'string' && self._LAYER_FILTER.exec(u.filter);
                                    if (m) tag = m[1];
                                });
                                dxDomain = cf ? self._rowGroups(dxRows.filter(function(r) {
                                    return r && r.__aov_pad !== true && (tag === null || r.__src === tag);
                                }), cf) : [];
                            }
                            t.calculate = self._dodgeXExpr(dx.field, self._fieldName(cf), dxDomain, dx.span, dx.scale);
                        });
                    });
                    spec._aov.dodgeX = Object.assign({}, dx, {by: self._fieldName(cf) || null, domain: dxDomain || []});
                }
                layers.forEach(function(l) {
                    if (!l.encoding) return;
                    if (l._keep_color) return;  // layer-fixed color (field outside remappable dims)
                    if (self._fixedMarkColor(l)) return;
                    if (cf) {
                        l.encoding.color = self._swatchColor(l._aovSwatch,
                            self._remappedColor(l.encoding.color, cf, _fieldTitle(cf)));
                    } else {
                        delete l.encoding.color;
                    }
                    // Sync tooltips: remove old color entries, add new
                    if (Array.isArray(l.encoding.tooltip)) {
                        l.encoding.tooltip = l.encoding.tooltip.filter(function(t) {
                            return t.type !== 'nominal' || t.field === (spec.facet && spec.facet.row && spec.facet.row.field) ||
                                   t.field === (spec.facet && spec.facet.column && spec.facet.column.field);
                        });
                        // Named by its picker label, as the axis remap below names its row.
                        if (cf) l.encoding.tooltip.push({field: cf, type: 'nominal', title: _fieldTitle(cf)});
                    }
                });
            }
        }

        // Count unique values for a field in the data (for nFacetCols hint)
        function countUnique(field) {
            return Math.max(self._distinctCount(spec.data && spec.data.values, field), 1);
        }

        // Unlinked facet axes (`config(facet=(; linkyaxes=:none))`) belong to
        // the facet: beside a flat `layer`, an independent x/y scale gives every
        // layer its own scale and axis. Julia keeps them off a flat spec and
        // records them as `_aovFacetResolve` (`_merge_facet_resolve!`), so they
        // come with the facet a remap adds and go with the one it removes.
        function facetResolve(faceted) {
            var scale = spec.resolve && spec.resolve.scale;
            if (faceted) {
                var unlinked = spec._aovFacetResolve && spec._aovFacetResolve.scale;
                if (!unlinked) return;
                spec.resolve = Object.assign({}, spec.resolve,
                    {scale: Object.assign({}, scale, unlinked)});
                return;
            }
            if (!scale) return;
            ['x', 'y'].forEach(function(ax) {
                if (scale[ax] === 'independent') delete scale[ax];
            });
            if (!Object.keys(scale).length) delete spec.resolve.scale;
            if (!Object.keys(spec.resolve).length) delete spec.resolve;
        }

        // Helper: wrap a non-faceted spec into faceted structure
        function wrapFaceted() {
            if (isFaceted) return;
            // A container-sized plot stays container-sized in facets; one with an
            // authored width keeps it as its cell width.
            var responsive = !!((spec._aov && spec._aov.fitWidth) || spec.width === 'container');
            if (spec.layer) {
                spec.spec = {layer: spec.layer};
                delete spec.layer;
            } else {
                // Single-view spec: move mark+encoding into spec.spec
                var inner = {};
                ['mark', 'encoding', 'transform', 'selection', 'params', '_aovLegend'].forEach(function(k) {
                    if (spec[k] !== undefined) { inner[k] = spec[k]; delete spec[k]; }
                });
                // Selections belong to the unit; variable parameters (a
                // frame's aov_frame) stay on the top level, where every
                // panel reads them.
                if (inner.params) {
                    var vars = inner.params.filter(function(p) { return !p.select; });
                    if (vars.length) {
                        spec.params = vars;
                        inner.params = inner.params.filter(function(p) { return p.select; });
                        if (!inner.params.length) delete inner.params;
                    }
                }
                spec.spec = inner;
            }
            // Width/height describe the child view in a facet operator.
            // Leaving height on the outer object loses the authored size;
            // a categorical axis then falls back to step sizing (and VL's
            // nearest-point overlay can compile an unbound datum expression).
            ['width', 'height'].forEach(function(k) {
                if (spec[k] !== undefined) { spec.spec[k] = spec[k]; delete spec[k]; }
            });
            spec.facet = {};
            facetResolve(true);
            // Remove single-view-only properties from outer spec
            delete spec.autosize;
            // Add _aov hint for responsive faceted sizing
            spec._aov = spec._aov || {};
            if (responsive) spec._aov.fitWidth = true;
            isFaceted = true;
            layers = spec.spec.layer || [spec.spec];
        }

        // Helper: unwrap faceted spec back to flat
        function unwrapFaceted() {
            if (!spec.facet) return;
            if (spec.facet.column || spec.facet.row || spec.facet.field) return;
            var inner = spec.spec || {};
            if (inner.layer) {
                spec.layer = inner.layer;
                ['width', 'height'].forEach(function(k) {
                    if (inner[k] !== undefined) spec[k] = inner[k];
                });
            } else {
                // Restore single-view keys
                Object.keys(inner).forEach(function(k) {
                    spec[k] = k === 'params' && spec.params ? spec.params.concat(inner[k]) : inner[k];
                });
            }
            delete spec.spec;
            delete spec.facet;
            facetResolve(false);
            if (!spec.layer) {
                if (spec._aov && spec._aov.fitWidth) {
                    // Restore measured complete-figure fitting, as
                    // `_embed_spec` does; height remains the plot area's.
                    spec.width = 'container';
                    spec.autosize = {type: 'pad', contains: 'padding'};
                    var kept = {};
                    ['frame', 'link', 'readout', 'select', 'yAir', 'zeroLine'].forEach(function(k) { if (spec._aov[k] !== undefined) kept[k] = spec._aov[k]; });
                    delete spec._aov;
                    if (Object.keys(kept).length) spec._aov = kept;
                }
                // An authored width came back from the cell above.
            } else {
                // Layered: use _aov marker for JS responsive sizing
                // (preserve keys such as maxWidth).
                spec._aov = spec._aov || {};
            }
            isFaceted = false;
            layers = spec.layer || [spec];
        }

        // Row and column facets. Either takes the place of a wrap (`layout=`),
        // as `layers_to_vl` has it; with neither, the authored wrap stays.
        ['row', 'column'].forEach(function(ch) {
            if (!(ch in mapping)) return;
            var field = mapping[ch];
            if (field) {
                wrapFaceted();
                if (spec.facet.field !== undefined) { spec.facet = {}; delete spec.columns; }
                spec.facet[ch] = {field: field, type: 'nominal', title: _fieldTitle(field)};
            } else if (spec.facet) {
                delete spec.facet[ch];
                unwrapFaceted();
            }
        });

        // Update _aov.nFacetCols for responsive sizing
        if (isFaceted && spec._aov && spec.facet) {
            if (spec.facet.column) {
                spec._aov.nFacetCols = countUnique(spec.facet.column.field);
            } else if (spec.facet.field) {
                // A wrap facet lays out at most `columns` panels per row.
                var nWrap = countUnique(spec.facet.field);
                spec._aov.nFacetCols = spec.columns ? Math.min(nWrap, spec.columns) : nWrap;
            } else {
                delete spec._aov.nFacetCols;
            }
        }

        _remapDetail(layers);
        layers.forEach(function(l) { _regroup(l, spec.facet); });
        if (_refit(split, layers, spec.facet)) layers = (isFaceted ? spec.spec : spec).layer;
        _remapAxis('x', layers);
        _remapAxis('y', layers);

        // Re-broadcast cross-source layers after row/column mutations
        // (color mutations need no broadcast — see _broadcastCrossSource).
        this._broadcastCrossSource(spec);

        return this._fitPanelLabels(this._withComboTransforms(spec, mapping));
    }
};
