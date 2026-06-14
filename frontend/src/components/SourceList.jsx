import { Box, Typography } from '@mui/material';

export default function SourceList({ papers }) {
  if (!papers || papers.length === 0) return null;
  return (
    <Box sx={{ mt: 1.5, pt: 1, borderTop: 1, borderColor: 'divider' }}>
      <Typography variant="caption" color="text.secondary" fontWeight="bold">
        引用论文（{papers.length} 篇）：
      </Typography>
      {papers.map((paper, index) => (
        <Box key={`${paper.literature_id || index}-${paper.title || index}`} sx={{ mt: 0.5 }}>
          <Typography variant="caption" color="primary">
            {paper.title || `文献 ${paper.literature_id}`}
          </Typography>
          {paper.authors && (
            <Typography variant="caption" color="text.secondary" display="block">
              {paper.authors}
            </Typography>
          )}
        </Box>
      ))}
    </Box>
  );
}
