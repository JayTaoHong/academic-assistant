export const NOTE_FIELDS = [
  ['core_contribution', '核心贡献'],
  ['method_summary', '方法摘要'],
  ['experiment_findings', '实验结论'],
  ['limitations', '局限性'],
  ['personal_thoughts', '我的想法'],
  ['open_questions', '待读问题'],
];

export const emptyStructuredNotes = () => Object.fromEntries(
  NOTE_FIELDS.map(([key]) => [key, ''])
);

export const parseStatusMeta = (status) => {
  switch (status) {
    case 'pending':
      return { label: '等待解析', color: 'default' };
    case 'processing':
      return { label: '解析中', color: 'warning' };
    case 'failed':
      return { label: '解析失败', color: 'error' };
    case 'duplicate':
      return { label: '已存在', color: 'info' };
    case 'completed':
    default:
      return { label: '已入库', color: 'success' };
  }
};
