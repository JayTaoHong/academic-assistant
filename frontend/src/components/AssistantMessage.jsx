import { Box, Collapse, IconButton, Tooltip, Typography } from '@mui/material';
import ExpandLessIcon from '@mui/icons-material/ExpandLess';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import MarkdownMessage from './MarkdownMessage';
import SourceList from './SourceList';
import SourceReferences from './SourceReferences';

export default function AssistantMessage({ msg, collapsed, onToggle }) {
  return (
    <Box>
      <Box
        sx={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 1,
          mb: collapsed ? 0 : 1,
        }}
      >
        <Typography variant="caption" color="text.secondary" fontWeight={700}>
          回答
        </Typography>
        <Tooltip title={collapsed ? '展开回答' : '收起回答'}>
          <IconButton
            size="small"
            onClick={onToggle}
            aria-label={collapsed ? '展开回答' : '收起回答'}
            sx={{ width: 28, height: 28 }}
          >
            {collapsed ? <ExpandMoreIcon fontSize="small" /> : <ExpandLessIcon fontSize="small" />}
          </IconButton>
        </Tooltip>
      </Box>
      <Collapse in={!collapsed} timeout="auto" unmountOnExit>
        <MarkdownMessage text={msg.text} />
        <SourceReferences sources={msg.sources} />
        {msg.referenced_papers && msg.referenced_papers.length > 0 && (
          <SourceList papers={msg.referenced_papers} />
        )}
      </Collapse>
    </Box>
  );
}
