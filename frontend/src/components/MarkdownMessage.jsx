import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import 'katex/dist/katex.min.css';
import { Box, Typography } from '@mui/material';

const hatText = (value) => `${value}\u0302`;

const plainLatexForDiagram = (expr) => expr
  .replace(/\\+hat\{([^{}]+)\}/g, (_, value) => hatText(value))
  .replace(/\\+bar\{([^{}]+)\}/g, '$1_bar')
  .replace(/\\+tilde\{([^{}]+)\}/g, '$1_tilde')
  .replace(/\\+([a-zA-Z]+)\{([^{}]*)\}/g, '$2')
  .replace(/\\+([a-zA-Z]+)/g, '$1')
  .replace(/[{}]/g, '');

const normalizeDiagramLine = (line) => line.replace(/\$([^$]+)\$/g, (_, expr) => plainLatexForDiagram(expr));

const textFromChildren = (children) => (
  Array.isArray(children) ? children.join('') : String(children ?? '')
);

const normalizeAssistantMarkdown = (text) => {
  const lines = text.split('\n');
  const normalized = [];
  let inCodeBlock = false;
  let inMathBlock = false;

  const isPipeRow = (line) => {
    const trimmed = line.trim();
    return trimmed.startsWith('|') && trimmed.endsWith('|') && trimmed.includes('|', 1);
  };
  const isPipeSeparator = (line) => /^\|[\s\-:|]+\|$/.test(line.trim());
  const tableSeparatorFor = (line) => {
    const cellCount = line.split('|').filter((cell) => cell.trim() !== '').length;
    return `| ${Array.from({ length: Math.max(cellCount, 1) }, () => '---').join(' | ')} |`;
  };
  const normalizeStrongMarkers = (line) => {
    if (!line.includes('**')) return line;
    let result = '';
    let cursor = 0;
    let opening = true;

    while (cursor < line.length) {
      const markerIndex = line.indexOf('**', cursor);
      if (markerIndex === -1) {
        result += line.slice(cursor);
        break;
      }

      if (opening) {
        result += line.slice(cursor, markerIndex);
        const prev = line[markerIndex - 1] || '';
        if (prev && !/\s/.test(prev)) result += ' ';
        result += '**';
      } else {
        result += line.slice(cursor, markerIndex) + '**';
        const next = line[markerIndex + 2] || '';
        if (next && !/[\s，。！？；：、,.!?;:)\]）】}]/.test(next)) result += ' ';
      }

      opening = !opening;
      cursor = markerIndex + 2;
    }

    return result;
  };
  const wrapLooseInlineMath = (line) => {
    if (!line.includes('\\') || line.includes('$')) return line;
    const latexCommand = /\\[a-zA-Z]+(?:\{[^{}]*\})?(?:_(?:\\?[a-zA-Z0-9]+|\{[^{}]*\}))?(?:\^(?:\\?[a-zA-Z0-9]+|\{[^{}]*\}))?/g;
    return line.replace(latexCommand, (match) => `$${match}$`);
  };
  const hasFormulaSyntax = (value) => /\\[a-zA-Z]+|[_^]\{?|≡|∈|∑|∥|ϵ|ε|μ|σ|τ|equiv|mathbb/.test(value);
  const normalizeParenthesizedFormula = (line) => {
    if (line.includes('$') || !hasFormulaSyntax(line)) return line;
    const citation = line.match(/(\s*\[[0-9S]+\])\s*$/);
    const suffix = citation ? citation[1] : '';
    const endLimit = citation ? citation.index : line.length;
    const colonIndex = Math.max(line.lastIndexOf('：', endLimit), line.lastIndexOf(':', endLimit));
    const start = line.indexOf('(', colonIndex >= 0 ? colonIndex : 0);
    const end = line.lastIndexOf(')', endLimit);
    if (start === -1 || end === -1 || end <= start) return line;

    const before = line.slice(0, start);
    const formula = line.slice(start + 1, end).trim().replace(/,\s*;/g, ',');
    const after = line.slice(end + 1, endLimit);
    if (!formula || !hasFormulaSyntax(formula)) return line;
    return `${before}$${formula}$${after}${suffix}`;
  };
  const isLooseDisplayMath = (line) => {
    const trimmed = line.trim();
    if (!trimmed || trimmed.includes('$') || isPipeRow(trimmed)) return false;
    if (/[\u4e00-\u9fff]/.test(trimmed)) return false;
    if (/^(#{1,6}|[-*+]\s+|\d+\.\s+)/.test(trimmed)) return false;
    const hasLatex = /\\[a-zA-Z]+|[_^]\{[^}]+\}|\\tag\{[^}]+\}/.test(trimmed);
    const hasEquation = /[=:]|\\left|\\right|\\sim|\\frac|\\sum|\\prod|\\int/.test(trimmed);
    return hasLatex && hasEquation;
  };
  const isAsciiDiagramLine = (line) => {
    const trimmed = line.trim();
    if (!trimmed) return false;
    if (isPipeRow(trimmed) || trimmed.startsWith('- ') || trimmed.startsWith('* ')) return false;
    return /[┌┐└┘─│├┤┬┴┼▼▲→←↔↕]/.test(line) || /^\s{2,}\S.*$/.test(line);
  };
  const convertTabTable = (startIndex) => {
    const rows = [];
    let j = startIndex;
    while (j < lines.length) {
      const row = lines[j];
      if (!row.trim() || row.trim().startsWith('```') || row.trim() === '$$') break;
      if (!row.includes('\t')) break;
      rows.push(row.split('\t').map((cell) => cell.trim()));
      j++;
    }
    if (rows.length < 2 || rows[0].length < 2) return null;
    const width = Math.max(...rows.map((row) => row.length));
    const pad = (row) => Array.from({ length: width }, (_, idx) => row[idx] || '');
    return {
      nextIndex: j,
      markdown: [
        `| ${pad(rows[0]).join(' | ')} |`,
        `| ${Array.from({ length: width }, () => '---').join(' | ')} |`,
        ...rows.slice(1).map((row) => `| ${pad(row).join(' | ')} |`),
      ],
    };
  };
  const convertAsciiDiagram = (startIndex) => {
    const block = [];
    let j = startIndex;
    while (j < lines.length) {
      const row = lines[j];
      if (!row.trim()) {
        if (block.length > 0) block.push(row);
        j++;
        continue;
      }
      if (!isAsciiDiagramLine(row)) break;
      block.push(row);
      j++;
    }
    const visibleLines = block.filter((row) => row.trim());
    if (visibleLines.length < 2) return null;
    return {
      nextIndex: j,
      markdown: ['```text', ...block.map(normalizeDiagramLine), '```'],
    };
  };

  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    const trimmed = line.trim();

    if (trimmed.startsWith('```')) {
      inCodeBlock = !inCodeBlock;
      normalized.push(line);
      continue;
    }
    const singleLineDisplayMath = trimmed.match(/^\$\$\s*(.+?)\s*\$\$$/);
    if (!inCodeBlock && singleLineDisplayMath) {
      normalized.push('$$', singleLineDisplayMath[1], '$$');
      continue;
    }
    if (!inCodeBlock && trimmed === '$$') {
      inMathBlock = !inMathBlock;
      normalized.push(line);
      continue;
    }
    if (inCodeBlock || inMathBlock) {
      normalized.push(line);
      continue;
    }

    const tabTable = convertTabTable(i);
    if (tabTable) {
      normalized.push(...tabTable.markdown);
      i = tabTable.nextIndex - 1;
      continue;
    }

    const asciiDiagram = convertAsciiDiagram(i);
    if (asciiDiagram) {
      normalized.push(...asciiDiagram.markdown);
      i = asciiDiagram.nextIndex - 1;
      continue;
    }

    line = line.replace(/^(\s*)•\s+/, '$1- ');
    line = normalizeStrongMarkers(line);
    line = normalizeParenthesizedFormula(line);
    if (isLooseDisplayMath(line)) {
      normalized.push(`$$\n${line.trim()}\n$$`);
      continue;
    }
    line = wrapLooseInlineMath(line);

    normalized.push(line);
    if (
      isPipeRow(line) &&
      isPipeRow(lines[i + 1] || '') &&
      !isPipeSeparator(lines[i + 1] || '') &&
      !isPipeRow(lines[i - 1] || '')
    ) {
      normalized.push(tableSeparatorFor(line));
    }
  }

  return normalized.join('\n');
};

export default function MarkdownMessage({ text }) {
  return (
    <Box
      sx={{
        fontSize: 14,
        lineHeight: 1.7,
        '& p': { my: 0.5 },
        '& h1, & h2, & h3, & h4': { mt: 1.5, mb: 0.75, lineHeight: 1.35 },
        '& ul, & ol': { my: 0.5, pl: 2.5 },
        '& li': { my: 0.25 },
        '& blockquote': {
          my: 1,
          mx: 0,
          pl: 1.5,
          borderLeft: '3px solid',
          borderColor: 'divider',
          color: 'text.secondary',
        },
        '& .katex-display': {
          my: 1,
          overflowX: 'auto',
          overflowY: 'hidden',
          py: 0.5,
        },
        '& .katex': {
          fontSize: '1em',
        },
      }}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[[rehypeKatex, { throwOnError: false, strict: false }]]}
        components={{
          h1: ({ children }) => <Typography variant="h6" fontWeight="bold" component="h1">{children}</Typography>,
          h2: ({ children }) => <Typography variant="subtitle1" fontWeight="bold" component="h2">{children}</Typography>,
          h3: ({ children }) => <Typography variant="subtitle2" fontWeight="bold" component="h3">{children}</Typography>,
          h4: ({ children }) => <Typography variant="body2" fontWeight="bold" component="h4">{children}</Typography>,
          p: ({ children }) => <Typography variant="body2" component="p" sx={{ lineHeight: 1.7 }}>{children}</Typography>,
          strong: ({ children }) => <Box component="strong" sx={{ fontWeight: 700 }}>{children}</Box>,
          table: ({ children }) => (
            <Box sx={{ my: 1, overflowX: 'auto', maxWidth: '100%' }}>
              <Box
                component="table"
                sx={{
                  borderCollapse: 'collapse',
                  minWidth: 520,
                  fontSize: 12,
                  '& th, & td': {
                    border: '1px solid',
                    borderColor: 'divider',
                    px: 1,
                    py: 0.75,
                    textAlign: 'left',
                    verticalAlign: 'top',
                    whiteSpace: 'nowrap',
                  },
                  '& th': {
                    bgcolor: 'grey.100',
                    fontWeight: 700,
                  },
                }}
              >
                {children}
              </Box>
            </Box>
          ),
          code: ({ className, children, ...props }) => {
            const isBlock = className;
            if (isBlock) {
              return (
                <Box component="code" className={className} sx={{ fontFamily: 'monospace', fontSize: 12 }} {...props}>
                  {normalizeDiagramLine(textFromChildren(children))}
                </Box>
              );
            }
            return (
              <Box
                component="code"
                sx={{
                  px: 0.5,
                  py: 0.1,
                  bgcolor: 'grey.100',
                  borderRadius: 0.5,
                  fontFamily: 'monospace',
                  fontSize: 12,
                }}
                {...props}
              >
                {children}
              </Box>
            );
          },
          pre: ({ children }) => (
            <Box
              component="pre"
              sx={{
                my: 1,
                p: 1.5,
                bgcolor: 'grey.900',
                color: 'grey.100',
                borderRadius: 1,
                overflowX: 'auto',
                whiteSpace: 'pre',
              }}
            >
              {children}
            </Box>
          ),
        }}
      >
        {normalizeAssistantMarkdown(text)}
      </ReactMarkdown>
    </Box>
  );
}
